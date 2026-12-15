"""Checks of the Earth-fixed topocentric Skyfield generator.

Run through `fixtures-generators/generate_skyfield_topocentric.sh test`.
"""

from functools import wraps
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import skyfield
from skyfield import functions
from skyfield.toposlib import wgs84
from skyfield.units import Angle, Distance

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "integrity_quality_scipy_skyfield.json"
sys.path.insert(0, str(HERE))
import gen_skyfield_topocentric as topocentric


def from_bits(text):
    return struct.unpack(">d", bytes.fromhex(text))[0]


class SkyfieldTopocentricGenerator(unittest.TestCase):
    def test_other_skyfield_version_is_rejected_before_writing(self):
        # Both writers, write_fixture and gen_integrity_quality_oracles.py,
        # take the rows from skyfield_cases() before they write.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / FIXTURE.name
            shutil.copyfile(FIXTURE, path)
            original = path.read_bytes()
            for version in ("1.54", "1.56"):
                with patch.object(skyfield, "__version__", version):
                    with self.assertRaisesRegex(RuntimeError, "Skyfield 1.55"):
                        topocentric.skyfield_cases()
                    with self.assertRaisesRegex(RuntimeError, "Skyfield 1.55"):
                        topocentric.write_fixture(path)
                self.assertEqual(path.read_bytes(), original)

    def test_each_expected_value_is_skyfield_mxv_of_the_displacement(self):
        real = functions.mxv
        calls = []

        @wraps(real)
        def recording(matrix, vector):
            result = real(matrix, vector)
            calls.append((np.array(matrix), np.array(vector), result))
            return result

        with patch.object(functions, "mxv", recording):
            cases = topocentric.skyfield_cases()
        self.assertEqual(len(cases), 72)
        self.assertEqual(len(calls), len(cases))
        observers = {}
        for case, (matrix, vector, result) in zip(cases, calls):
            station = tuple(from_bits(value) for value in case["station_deg_km"])
            if station not in observers:
                latitude, longitude, height_km = station
                observers[station] = wgs84.latlon(
                    latitude, longitude, elevation_m=height_km * 1000.0
                )
            observer = observers[station]
            target_km = np.array([from_bits(value) for value in case["target_itrs_km"]])
            displacement = Distance(km=target_km).au - observer.itrs_xyz.au
            self.assertEqual(matrix.tobytes(), observer._R_latlon.tobytes())
            self.assertEqual(vector.tobytes(), displacement.tobytes())
            radius, altitude, bearing = functions.to_spherical(result)
            for label, value in (
                ("azimuth_deg", Angle(radians=bearing).degrees),
                ("elevation_deg", Angle(radians=altitude).degrees),
                ("range_km", Distance(au=radius).km),
            ):
                self.assertEqual(case[label], topocentric.bits(float(value)), label)
        self.assertEqual(topocentric.skyfield_cases(), cases)

    def test_committed_rows_and_provenance_are_current(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / FIXTURE.name
            shutil.copyfile(FIXTURE, path)
            topocentric.write_fixture(path)
            self.assertEqual(path.read_bytes(), FIXTURE.read_bytes())


if __name__ == "__main__":
    unittest.main()
