"""Check the carrier reference independently of the numeric fixture."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent


def classpath(archives):
    return subprocess.run(
        [sys.executable, HERE / "classpath.py", archives],
        text=True, capture_output=True, check=False,
    )


class CarrierReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = classpath(os.environ["OREKIT_CP"])
        result.check_returncode()
        cls.pinned = result.stdout.strip()

    def test_missing_or_substituted_archive(self):
        archives = self.pinned.split(os.pathsep)
        with tempfile.TemporaryDirectory() as directory:
            for name in ("orekit-13.1.10.jar", "hipparchus-core-4.0.3.jar"):
                other = [jar for jar in archives if Path(jar).name != name]
                substitute = Path(directory) / name
                substitute.write_bytes(Path(other[0]).read_bytes())
                for files in (other, other + [str(substitute)]):
                    result = classpath(os.pathsep.join(files))
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(name, result.stderr)

    def test_combined_wavelengths_use_orekit(self):
        # For these signals a local division gives identical bits. Check
        # both combined-signal calls in the compiled carrier expression.
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                ["javac", "-cp", self.pinned, "-d", directory, HERE / "Carrier.java"],
                check=True,
            )
            code = subprocess.check_output(
                ["javap", "-c", "-cp", directory, "Carrier"], text=True,
            )
        self.assertEqual(code.count("org/orekit/gnss/RadioWave.getWavelength:()D"), 2)
        self.assertNotIn("ddiv", code)


if __name__ == "__main__":
    unittest.main()
