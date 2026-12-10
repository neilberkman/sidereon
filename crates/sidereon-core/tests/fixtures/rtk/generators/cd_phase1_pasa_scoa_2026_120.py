"""GPS navigation and satellite clocks for the 10:00–12:00 GPST PASA/SCOA arc.

Arguments are the daily BRDC00WRD_R_20261200000_01D_MN.rnx.gz and
IGS0OPSFIN_20261200000_01D_30S_CLK.CLK.gz products, respectively, from
https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2026/120/ and
https://igs.bkg.bund.de/root_ftp/IGS/products/2416/.
"""

import argparse
import gzip
import hashlib
from pathlib import Path

FIX = Path(__file__).resolve().parents[2]


def product(path, digest):
    raw = gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected daily product: {path}")
    lines = raw.decode("ascii").splitlines(keepends=True)
    end = next(i for i, line in enumerate(lines) if "END OF HEADER" in line) + 1
    return lines[:end], lines[end:]


def gps_nav(path):
    header, body = product(path, "6709669c3f2760638170ff3b8b1c4a3add7a5fb3c2b4bef21c1dccb0c1fccd1e")
    keep = False
    records = []
    for line in body:
        if line[0] != " ":
            keep = line.startswith("G") and "2026 04 30 08" <= line[4:17] < "2026 04 30 14"
        if keep:
            records.append(line)
    if not records or len(records) % 8:
        raise ValueError("incomplete GPS ephemerides")
    return "".join(header + records)


def gps_clock(path):
    header, body = product(path, "da245704ff7738e91b3a5344d2549a5ffc7b1f39be16d0050bb8eea64db55cf6")
    records = []
    for line in body:
        if line.startswith("AS G"):
            hour, minute, second = line.split()[5:8]
            seconds = 3600 * int(hour) + 60 * int(minute) + float(second)
            if 35970 <= seconds <= 43200:
                records.append(line)
    if not records:
        raise ValueError("missing GPS clock records")
    return "".join(header + records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nav", type=Path)
    parser.add_argument("clk", type=Path)
    args = parser.parse_args()
    nav, clk = gps_nav(args.nav), gps_clock(args.clk)
    (FIX / "nav/BRDC00WRD_2026120_0800-1400_GPS.rnx").write_bytes(nav.encode("ascii"))
    (FIX / "clk/IGS0OPSFIN_2026120_095930-120000_GPS.clk").write_bytes(clk.encode("ascii"))
