"""Earth-fixed topocentric azimuth, elevation and range."""

import hashlib
import json
import math
import struct
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import skyfield
from skyfield.toposlib import wgs84
from skyfield.constants import AU_KM
from skyfield.functions import to_spherical
from skyfield.units import Angle, Distance

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fixtures-generators"))
import rust_libm_port


def provenance():
    return {
        "skyfield_version": skyfield.__version__,
        "skyfield_generator": Path(__file__).name,
        "skyfield_generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "skyfield_math": (
            "Skyfield sin, cos, atan2 and hypot use libm 0.2.16 operation order "
            "to fix platform-dependent last bits. The ENU products and sums "
            "are evaluated in coordinate order in binary64."
        ),
    }



def bits(value):
    return f"{struct.unpack('>Q', struct.pack('>d', value))[0]:016x}"


def dot(a, b):
    result = 0.0
    for x, y in zip(a, b):
        result += float(x) * float(y)
    return result


def skyfield_cases():
    cases = []
    sites = [(51.5, -0.1, 0.011), (40.7, -74.0, 0.010), (-33.86, 151.21, 0.058)]
    for site_index, (lat, lon, height) in enumerate(sites):
        with patch("skyfield.toposlib.sin", rust_libm_port.sin), \
             patch("skyfield.toposlib.cos", rust_libm_port.cos), \
             patch("skyfield.functions.sin", rust_libm_port.sin), \
             patch("skyfield.functions.cos", rust_libm_port.cos):
            observer = wgs84.latlon(lat, lon, elevation_m=height * 1000.0)
        origin = [float(x) for x in observer.itrs_xyz.au]
        rotation = observer._R_latlon
        azimuth = math.radians(37.0 + site_index * 71.0)
        for mask in (11.0, 15.0, 22.0, 30.0, 44.0, 60.0, 69.0, 88.0):
            for offset in (-1e-6, 0.0, 1e-6):
                elevation = math.radians(mask + offset)
                horizontal = 20000.0 * math.cos(elevation)
                local = (
                    horizontal * math.cos(azimuth),
                    horizontal * math.sin(azimuth),
                    20000.0 * math.sin(elevation),
                )
                target = [p * AU_KM + dot(row, local) for p, row in zip(origin, rotation.T)]
                delta = [p / AU_KM - q for p, q in zip(target, origin)]
                with patch("skyfield.functions.arctan2", rust_libm_port.atan2), \
                     patch("skyfield.functions.hypot", rust_libm_port.hypot):
                    radius, altitude, bearing = to_spherical(
                        np.array([dot(row, delta) for row in rotation])
                    )
                altitude = float(Angle(radians=altitude).degrees)
                bearing = float(Angle(radians=bearing).degrees)
                distance = float(Distance(au=radius).km)
                elevation_mask = altitude if offset == 0.0 else mask
                cases.append({
                    "station_deg_km": [bits(x) for x in (lat, lon, height)],
                    "target_itrs_km": [bits(x) for x in target],
                    "mask_deg": bits(elevation_mask),
                    "azimuth_deg": bits(bearing),
                    "elevation_deg": bits(altitude),
                    "range_km": bits(distance),
                    "visible": altitude >= elevation_mask,
                })
    return cases


if __name__ == "__main__":
    print(json.dumps({"provenance": provenance(), "skyfield_cases": skyfield_cases()}, indent=2))
