"""The skyfield side's timed call: Skyfield's search returning arrays, with no
value written as text, giving the same bits as the fixture generator's
`search` on the row's pair.

Run with the row's venv: python -m unittest discover -s <this directory>.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import python_side  # noqa: E402


def write_pair(workdir: Path) -> None:
    """inputs/pair.json as `prepare` writes it: ISS and Tianhe, one day from
    the ISS element-set epoch."""
    from sgp4.api import Satrec

    stations = {name: (l1, l2) for name, l1, l2 in
                python_side.read_tle_file(python_side.STATIONS)}
    primary, secondary = (stations[name] for name in python_side.PAIR)
    satrec = Satrec.twoline2rv(*primary)
    start = (satrec.jdsatepoch, satrec.jdsatepochF)
    end = (satrec.jdsatepoch, satrec.jdsatepochF + 1.0)
    (workdir / "inputs").mkdir(parents=True)
    (workdir / "inputs" / "pair.json").write_text(json.dumps({
        "names": list(python_side.PAIR), "primary": list(primary), "secondary": list(secondary),
        "start": [python_side.to_bits(v) for v in start],
        "end": [python_side.to_bits(v) for v in end]}))


class TimedCall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.workdir = Path(cls.tmp.name)
        write_pair(cls.workdir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_no_value_is_written_as_text(self):
        import generate_skyfield_tca

        timed = python_side.call("skyfield", "pair_1day", self.workdir)
        calls = []

        def counted(function):
            def wrapper(value):
                calls.append(value)
                return function(value)

            return wrapper

        bits, to_bits = generate_skyfield_tca.bits, python_side.to_bits
        with mock.patch.object(generate_skyfield_tca, "bits", counted(bits)), \
                mock.patch.object(python_side, "to_bits", counted(to_bits)):
            result = timed()
        self.assertEqual(calls, [])
        arrays, = result
        self.assertTrue(all(isinstance(value, np.ndarray) for value in arrays.values()))
        self.assertGreater(len(arrays["km"]), 0)

    def test_same_bits_as_the_generator_search(self):
        timed = [python_side.minima_events(arrays)
                 for arrays in python_side.call("skyfield", "pair_1day", self.workdir)()]
        reference = python_side.call("skyfield", "pair_1day", self.workdir, reference=True)()
        self.assertGreater(len(reference[0]), 0)
        self.assertEqual(timed, reference)


if __name__ == "__main__":
    unittest.main()
