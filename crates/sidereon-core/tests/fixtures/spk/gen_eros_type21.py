#!/usr/bin/env python3
"""433 Eros, JPL Horizons SPK (Sun-centered, J2000, 2024–2025)."""

import base64
import json
import os
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = os.path.join(HERE, "horizons_eros_type21.bsp")

START_TIME = "2024-01-01"
STOP_TIME = "2025-01-01"


def download_kernel() -> None:
    params = {
        "format": "json",
        "EPHEM_TYPE": "SPK",
        "COMMAND": "433;",
        "START_TIME": START_TIME,
        "STOP_TIME": STOP_TIME,
        "OBJ_DATA": "NO",
    }
    url = "https://ssd.jpl.nasa.gov/api/horizons.api?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as resp:
        payload = json.load(resp)
    if "spk" not in payload:
        raise SystemExit("Horizons did not return an SPK: " + payload.get("result", "")[:400])
    with open(KERNEL, "wb") as fh:
        fh.write(base64.b64decode(payload["spk"]))


if __name__ == "__main__":
    download_kernel()
