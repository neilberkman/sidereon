"""The plate-motion generator refuses any other pyproj, PROJ, or unpinned PROJ build.

Each test runs ``generate_plate_motion_proj.py`` on a copy of the fixture with a
stand-in ``pyproj`` that reports the given versions and records any CRS or
transformer construction. The generator must exit with a message before it
constructs anything, and leave the destination byte-identical.

Run: ``python3 -m unittest test_generate_plate_motion_proj`` from this directory.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = Path(__file__).resolve().parent
GENERATOR = HERE / "generate_plate_motion_proj.py"
FIXTURE = HERE.parent / "tests" / "fixtures" / "frame_catalog" / "plate_motion_proj.json"

STAND_IN = textwrap.dedent(
    """
    import os
    from pathlib import Path

    __version__ = os.environ["STAND_IN_PYPROJ_VERSION"]
    proj_version_str = os.environ["STAND_IN_PROJ_VERSION"]


    def _construct(*args, **kwargs):
        Path(os.environ["STAND_IN_MARKER"]).write_text("constructed")
        raise AssertionError("constructed before the environment was verified")


    class CRS:
        from_epsg = staticmethod(_construct)
        from_user_input = staticmethod(_construct)

        def __init__(self, *args, **kwargs):
            _construct()


    class Transformer:
        from_crs = staticmethod(_construct)
        from_pipeline = staticmethod(_construct)
    """
)


def pin(requirements, package):
    for line in requirements.read_text().splitlines():
        if line.startswith(f"{package}=="):
            return line.split("==", 1)[1]
    raise AssertionError(f"{package} is not pinned in {requirements.name}")


class EnvironmentGuard(unittest.TestCase):
    def refused(self, pyproj_version, proj_version):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproj").mkdir()
            (root / "pyproj" / "__init__.py").write_text(STAND_IN)
            destination = root / "fixture" / FIXTURE.name
            destination.parent.mkdir()
            shutil.copyfile(FIXTURE, destination)
            original = destination.read_bytes()
            marker = root / "constructed"
            env = dict(
                os.environ,
                PYTHONPATH=str(root),
                STAND_IN_PYPROJ_VERSION=pyproj_version,
                STAND_IN_PROJ_VERSION=proj_version,
                STAND_IN_MARKER=str(marker),
            )
            result = subprocess.run(
                [sys.executable, GENERATOR, "--fixture", destination],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(marker.exists(), "a CRS or transformer was constructed")
            self.assertEqual(destination.read_bytes(), original)
            self.assertEqual([path.name for path in destination.parent.iterdir()], [FIXTURE.name])
            return result.stderr

    def test_shared_environment(self):
        # requirements.txt pins pyproj 3.7.2, whose wheels bundle PROJ 9.5.1.
        version = pin(HERE / "requirements.txt", "pyproj")
        self.assertNotEqual(version, "3.8.0")
        stderr = self.refused(version, "9.5.1")
        self.assertIn(f"pyproj 3.8.0 is required, found pyproj {version}", stderr)

    def test_other_pyproj_on_pinned_proj(self):
        stderr = self.refused("3.7.2", "9.8.1")
        self.assertIn("pyproj 3.8.0 is required, found pyproj 3.7.2", stderr)

    def test_pinned_pyproj_on_other_proj(self):
        stderr = self.refused("3.8.0", "9.8.0")
        self.assertIn("PROJ 9.8.1 is required, found PROJ 9.8.0", stderr)

    def test_pinned_versions_without_the_pinned_library(self):
        stderr = self.refused("3.8.0", "9.8.1")
        self.assertIn("expected one loaded PROJ library, found none", stderr)

    def test_isolated_pin(self):
        self.assertEqual(pin(HERE / "requirements-plate-motion-proj.txt", "pyproj"), "3.8.0")


if __name__ == "__main__":
    unittest.main()
