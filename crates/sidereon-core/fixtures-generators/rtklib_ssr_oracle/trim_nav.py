"""Derive tests/fixtures/ssr/BRDC00WRD_S_20261880000_01D_MN_SSR_20261881400.rnx.

    python3 trim_nav.py BRDC00WRD_S_20261880000_01D_MN.rnx OUT.rnx

The input is the decompressed BKG/IGS multi-GNSS broadcast file
https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2026/188/BRDC00WRD_S_20261880000_01D_MN.rnx.gz
(SHA-256 of the .gz: 7067101251e9857397d07100d71169dd741e76bf1715418ff2a513aa62ff5d11).
The header is kept without its COMMENT lines and the records below are copied verbatim,
in file order:

- GPS: the LNAV records of 2026-07-07 16:00:00, and of 15:59:44 for G23 and G27, the
  records the SSRA03IGS0 1060 frames of
  tests/fixtures/ssr/SSRA03IGS0_2026188140760_3epoch.rtcm3 name.
- Galileo: the I/NAV records (data sources 517) whose IODnav a SSRA03IGS0 1243 frame
  names for that satellite, and the next I/NAV record of the satellite, except the
  named records of E09 (IODnav 116) and E25 (IODnav 114). Their corrections name an
  issue the file does not hold.
- GLONASS: the records of 13:45:00 and 14:15:00 UTC of the satellites in the 1066
  frames, except R24 at 14:15:00, the record its corrections name (tb 69).
- BeiDou: the records of 14:00:00 BDT of the satellites in the 1261 frames.
- SBAS: the records of S31, S33 and S35 of 14:05:52, one record each, healthy and with
  a URA of 2 m, for the SBAS corrections of rtklib_encoded_ssr_high_rate.rtcm3.
"""
import sys

GALILEO_NAMED = {
    "E02": {117}, "E03": {117}, "E04": {117}, "E05": {117}, "E06": {111}, "E07": {117},
    "E08": {111}, "E09": {116}, "E10": {114}, "E11": {113}, "E12": {117}, "E13": {117},
    "E15": {117}, "E16": {116}, "E19": {114}, "E21": {117}, "E23": {117}, "E25": {114},
    "E26": {117}, "E27": {117}, "E28": {111}, "E29": {111}, "E30": {117}, "E31": {114},
    "E33": {111}, "E34": {116, 117}, "E36": {117},
}
GALILEO_LEFT_OUT = {("E09", 116), ("E25", 114)}
GLONASS = {"R%02d" % p for p in (2, 3, 4, 5, 7, 8, 9, 11, 12, 14, 15, 16, 17, 18, 21, 22, 24)}
GLONASS_LEFT_OUT = {("R24", "2026 07 07 14 15 00")}
BEIDOU = {"C%02d" % p for p in list(range(19, 40)) + [41, 42]}
SBAS = {"S31", "S33", "S35"}


def records(lines):
    i = 0
    while i < len(lines):
        system = lines[i][0]
        count = 8
        if system in "RS":
            count = 4
            if i + 4 < len(lines) and lines[i + 4].startswith("    "):
                count = 5
        yield lines[i:i + count]
        i += count


def field(record, index):
    """Field `index` of a record: 0..2 the clock terms of line 0, then four per line."""
    if index < 3:
        text = record[0][23 + 19 * index:42 + 19 * index]
    else:
        line, slot = divmod(index - 3, 4)
        text = record[line + 1][4 + 19 * slot:23 + 19 * slot]
    return float(text.replace("D", "E"))


def main(src, dst):
    lines = open(src).read().splitlines()
    end = next(k for k, line in enumerate(lines) if "END OF HEADER" in line) + 1
    header = [line for line in lines[:end] if line[60:].rstrip() != "COMMENT"]
    body = list(records(lines[end:]))
    keep = [False] * len(body)
    galileo = {}
    for k, record in enumerate(body):
        sat, epoch = record[0][:3], record[0][4:23]
        if sat[0] == "G":
            keep[k] = epoch == "2026 07 07 16 00 00" or (
                sat in ("G23", "G27") and epoch == "2026 07 07 15 59 44")
        elif sat[0] == "E" and sat in GALILEO_NAMED and int(field(record, 20)) == 517:
            galileo.setdefault(sat, []).append(k)
        elif sat in GLONASS:
            keep[k] = epoch in ("2026 07 07 13 45 00", "2026 07 07 14 15 00") and (
                sat, epoch) not in GLONASS_LEFT_OUT
        elif sat in BEIDOU:
            keep[k] = epoch == "2026 07 07 14 00 00"
        elif sat in SBAS:
            keep[k] = epoch == "2026 07 07 14 05 52"
    for sat, indices in galileo.items():
        indices.sort(key=lambda k: field(body[k], 11))
        found = set()
        for n, k in enumerate(indices):
            issue = int(field(body[k], 3))
            if issue in GALILEO_NAMED[sat]:
                found.add(issue)
                keep[k] = (sat, issue) not in GALILEO_LEFT_OUT
                if n + 1 < len(indices):
                    keep[indices[n + 1]] = True
        if found != GALILEO_NAMED[sat]:
            raise SystemExit("%s: no I/NAV record of IODnav %s" % (sat, GALILEO_NAMED[sat] - found))
    out = header + [line for k, record in enumerate(body) if keep[k] for line in record]
    with open(dst, "w") as handle:
        handle.write("\n".join(out) + "\n")
    counts = {}
    for k, record in enumerate(body):
        if keep[k]:
            counts[record[0][0]] = counts.get(record[0][0], 0) + 1
    print(counts, file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
