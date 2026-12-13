import json
import hashlib
from pathlib import Path
import struct
import sys

import mpmath as mp

assert mp.__version__ == "1.4.1"
mp.mp.dps = 100


def value(bits):
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def bits(value):
    return struct.pack(">d", float(value)).hex()


data = json.load(sys.stdin)
fixture_root = Path(sys.argv[1])
data["input_sha256"] = {
    path: hashlib.sha256((fixture_root / path).read_bytes()).hexdigest()
    for path in (
        "nav/ESBC00DNK_R_20201770000_01D_MN.rnx",
        "sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3",
        "rtcm/families/rtk2go_ormalingen_msm5.rtcm3",
        "rtcm/gmsd7_20121014.rtcm3",
    )
}
c = mp.mpf(299792458)
for row, carrier in zip(data["measurements"]["combinations"], data["carrier"], strict=True):
    l1, l2, _, wavelength, _, _ = (mp.mpf(value(raw)) for raw in carrier)
    mw = mp.mpf(value(row["ppp_gf_mw_narrow_if_phase_code"][1]))
    row["composed_gf_m_wide_lane_cycles"] = [bits(l1 - l2), bits(mw / wavelength)]

for row in data["measurements"]["dgnss"]:
    whole, fraction = row["receive"]
    code, placing = map(value, row["code_placement_raw_corrected_range"][:2])
    travel_time = code / float(c)
    receive = mp.mpf(whole) + mp.mpf(value(fraction))
    clock_epoch = receive - mp.mpf(travel_time)
    transmit_epoch = clock_epoch - mp.mpf(placing)
    for name, epoch in (("exact_clock_epoch", clock_epoch), ("exact_transmit_epoch", transmit_epoch)):
        whole = int(mp.floor(epoch))
        row[name] = [whole, bits(epoch - whole)]

frequencies = {
    tuple(row["frequencies"])
    for row in data["measurements"]["combinations"]
}
offsets = []
for pair in sorted(frequencies):
    f1, f2 = map(lambda raw: mp.mpf(value(raw)), pair)
    for integer in (-5, 3):
        offsets.append({
            "frequencies": pair,
            "integer": integer,
            "meters": bits(c * f2 * integer / (f1**2 - f2**2)),
        })

conversions = [
    (float.fromhex("0x1.6543210123456p+10"), 1575420000.0),
    (float.fromhex("-0x1.2eb01dc391a20p+12"), 1248625000.0),
    (float.fromhex("0x1p+1000"), float(c)),
]
data["mpmath"] = {
    "version": mp.__version__,
    "decimal_digits": mp.mp.dps,
    "offsets": offsets,
    "conversions": [
        [bits(x), bits(f), bits(-mp.mpf(x) * c / f), bits(-mp.mpf(x) * f / c)]
        for x, f in conversions
    ],
    "mean_cases": [
        [[bits(x) for x in samples], bits(mp.fsum(map(mp.mpf, samples)) / len(samples))]
        for samples in ([3.125, 3.375], [-3.375, -3.125], [3.0, 4.0], [-4.0, -3.0])
    ],
}
json.dump(data, sys.stdout, indent=2)
print()
