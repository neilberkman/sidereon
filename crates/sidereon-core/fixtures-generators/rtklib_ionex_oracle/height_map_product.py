#!/usr/bin/env python3
"""Write tests/fixtures/ionex/COD0OPSFIN_20240010000_01D_01H_GIM_trim_height_maps.INX.

The product is the committed COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX, the
CODE final GIM for 2024 day 001 cut to three maps and the latitudes 2.5 to
-2.5, with a HEIGHT MAP after its RMS maps for each of its TEC maps. Each
height map has the epoch and the band records of its TEC map and gives every
node 500 at the header exponent of -1, 50.0 km. IONEX 1 computes a node's
height above the base radius as HGT1 plus that value, so the single layer of
this product lies at 450.0 + 50.0 = 500.0 km. Two COMMENT records before the
auxiliary data say so. Nothing else changes.

usage: python3 -I height_map_product.py [output]
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
FIXTURES = HERE.parent.parent / "tests" / "fixtures" / "ionex"
SOURCE = FIXTURES / "COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX"
OUTPUT = FIXTURES / "COD0OPSFIN_20240010000_01D_01H_GIM_trim_height_maps.INX"
SOURCE_SHA256 = "fd1027c6b480f9c80adfc09e08e4807943df5eb665f543141621148f56d18d83"

# Every node's height, in units of 10**EXPONENT km at the header's exponent.
HEIGHT_VALUE = 500
EXPONENT = -1
COMMENTS = [
    "Height maps 1 to 3 added: every node 500 at exponent -1,",
    "50.0 km above HGT1, a single layer at 500.0 km",
]


def record(data, label):
    if len(data) > 60:
        raise SystemExit(f"record data wider than 60 columns: {data!r}")
    return f"{data:<60}{label}".rstrip()


def main():
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT
    raw = SOURCE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise SystemExit(f"{SOURCE.name}: SHA-256 {digest}, expected {SOURCE_SHA256}")
    lines = raw.decode("ascii").split("\n")
    if lines[-1] != "":
        raise SystemExit(f"{SOURCE.name}: no final newline")
    lines.pop()

    labels = [line[60:].strip() for line in lines]
    exponent = [line[:60].split() for line, label in zip(lines, labels) if label == "EXPONENT"]
    if exponent != [[str(EXPONENT)]]:
        raise SystemExit(f"{SOURCE.name}: header EXPONENT {exponent}, expected {EXPONENT}")

    # The TEC maps: each map's epoch record and band records, in order.
    maps = []
    current = None
    for line, label in zip(lines, labels):
        if label == "START OF TEC MAP":
            current = {"number": int(line[:60]), "epoch": None, "bands": []}
        elif label == "END OF TEC MAP":
            maps.append(current)
            current = None
        elif current is not None and label == "EPOCH OF CURRENT MAP":
            current["epoch"] = line
        elif current is not None and label == "LAT/LON1/LON2/DLON/H":
            current["bands"].append(line)
    if [m["number"] for m in maps] != [1, 2, 3]:
        raise SystemExit(f"{SOURCE.name}: TEC maps {[m['number'] for m in maps]}")

    height_lines = []
    for m in maps:
        height_lines.append(record(f"{m['number']:6d}", "START OF HEIGHT MAP"))
        height_lines.append(m["epoch"])
        for band in m["bands"]:
            lon1, lon2, dlon = (float(band[c:c + 6]) for c in (8, 14, 20))
            count = round((lon2 - lon1) / dlon) + 1
            height_lines.append(band)
            for start in range(0, count, 16):
                height_lines.append(f"{HEIGHT_VALUE:5d}" * min(16, count - start))
        height_lines.append(record(f"{m['number']:6d}", "END OF HEIGHT MAP"))

    aux = labels.index("START OF AUX DATA")
    last_rms = len(labels) - 1 - labels[::-1].index("END OF RMS MAP")
    if labels[last_rms + 1:] != ["END OF FILE"]:
        raise SystemExit(f"{SOURCE.name}: records after the last RMS map")
    body = (
        lines[:aux]
        + [record(text, "COMMENT") for text in COMMENTS]
        + lines[aux:last_rms + 1]
        + height_lines
        + lines[last_rms + 1:]
    )
    text = "\n".join(body) + "\n"
    out.write_text(text, encoding="ascii")
    print(f"wrote {out}: {len(body)} lines, {len(text)} bytes, SHA-256 "
          f"{hashlib.sha256(text.encode('ascii')).hexdigest()}")


if __name__ == "__main__":
    main()
