"""The terrain horizon oracle generator refuses any unpinned PROJ build.

Run on Linux: ``python3 -m unittest test_generate`` from this directory.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate  # noqa: E402

FIXTURE = HERE.parents[1] / "tests" / "fixtures" / "dted" / "terrain_horizon_gdal_rtklib.json"


def make_elf_with_switches(switches: list[str] | None) -> bytes:
    """Construct a minimal 64-bit little-endian ELF image with optional .GCC.command.line."""
    shstrtab = b"\x00.shstrtab\x00"
    cmd_name_off = len(shstrtab)
    if switches is not None:
        shstrtab += b".GCC.command.line\x00"
        cmd_bytes = b"\x00".join(s.encode("utf-8") for s in switches) + b"\x00"
    else:
        cmd_bytes = b""

    ehdr_size = 64
    shstr_off = ehdr_size
    cmd_off = shstr_off + len(shstrtab)
    shoff = cmd_off + len(cmd_bytes)
    shnum = 3 if switches is not None else 2

    ehdr = bytearray(ehdr_size)
    ehdr[0:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", ehdr, 0x28, shoff)
    struct.pack_into("<HHH", ehdr, 0x3A, 64, shnum, 1)

    null_shdr = b"\x00" * 64
    shstr_shdr = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    sections = null_shdr + shstr_shdr
    if switches is not None:
        cmd_shdr = struct.pack(
            "<IIQQQQIIQQ", cmd_name_off, 1, 0, 0, cmd_off, len(cmd_bytes), 0, 0, 1, 0
        )
        sections += cmd_shdr

    return bytes(ehdr) + shstrtab + cmd_bytes + sections


class ProjGuardTest(unittest.TestCase):
    def run_generator_with_stub(
        self, reported_version: str, reported_lib: Path, passed_lib: Path
    ) -> tuple[subprocess.CompletedProcess[str], bytes, bytes, Path]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / FIXTURE.name
            shutil.copyfile(FIXTURE, destination)
            original = destination.read_bytes()
            net_record = root / "proj_network.txt"
            stub = root / "proj_vgrid"
            stub.write_text(
                textwrap.dedent(
                    f"""\
                    #!/usr/bin/env python3
                    import os, sys
                    from pathlib import Path
                    Path({str(net_record)!r}).write_text(os.environ.get("PROJ_NETWORK", ""))
                    if sys.argv[1:] == ["--info"]:
                        print({reported_version!r} + "\\t" + {str(reported_lib)!r})
                        raise SystemExit(0)
                    raise SystemExit(2)
                    """
                ),
                encoding="utf-8",
            )
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)

            dummy = root / "dummy"
            dummy.write_bytes(b"stub")
            result = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "generate.py"),
                    "--dted-point",
                    str(dummy),
                    "--rtklib-step",
                    str(dummy),
                    "--proj-vgrid",
                    str(stub),
                    "--preload-so",
                    str(dummy),
                    "--rtklib-flags=-ffp-contract=off",
                    "--gdal-flags=-ffp-contract=off",
                    "--proj-lib",
                    str(passed_lib),
                    "--fixture",
                    str(destination),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            after = destination.read_bytes()
            net_value = net_record.read_text(encoding="utf-8") if net_record.exists() else ""
            return result, original, after, Path(net_value)

    def test_refuses_wrong_proj_version_and_sets_network_off(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake_lib = Path(directory) / "libproj.so.25.9.3.1"
            fake_lib.write_bytes(make_elf_with_switches(["-ffp-contract=off -fno-fast-math"]))
            result, before, after, net = self.run_generator_with_stub("9.3.1", fake_lib, fake_lib)
            self.assertEqual(result.returncode, 1)
            self.assertIn("PROJ 9.3.0 is required, found PROJ 9.3.1", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(after, before)
            self.assertEqual(str(net), "OFF")

    def test_refuses_mismatched_loaded_library(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lib_a = Path(directory) / "libproj_a.so"
            lib_b = Path(directory) / "libproj_b.so"
            lib_a.write_bytes(b"a")
            lib_b.write_bytes(b"b")
            result, before, after, _ = self.run_generator_with_stub("9.3.0", lib_a, lib_b)
            self.assertEqual(result.returncode, 1)
            self.assertIn("proj_vgrid loaded", result.stderr)
            self.assertEqual(after, before)

    def test_refuses_unpinned_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake_lib = Path(directory) / "libproj.so.25.9.3.0"
            fake_lib.write_bytes(make_elf_with_switches(["-ffp-contract=off -fno-fast-math"]))
            result, before, after, _ = self.run_generator_with_stub("9.3.0", fake_lib, fake_lib)
            self.assertEqual(result.returncode, 1)
            self.assertIn("SHA-256 is", result.stderr)
            self.assertEqual(after, before)

    def test_validate_proj_switches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            no_switches = root / "no_switches.so"
            no_switches.write_bytes(make_elf_with_switches(None))
            with self.assertRaisesRegex(generate.EnvironmentMismatch, "records no compiler switches"):
                generate.validate_proj_switches(no_switches)

            missing_flag = root / "missing_flag.so"
            missing_flag.write_bytes(make_elf_with_switches(["GNU C++11 -O3 -fno-fast-math"]))
            with self.assertRaisesRegex(generate.EnvironmentMismatch, "-ffp-contract=off"):
                generate.validate_proj_switches(missing_flag)

            unsafe_flag = root / "unsafe_flag.so"
            unsafe_flag.write_bytes(
                make_elf_with_switches(["GNU C++11 -O3 -ffp-contract=off -fno-fast-math -ffast-math"])
            )
            with self.assertRaisesRegex(generate.EnvironmentMismatch, "-ffast-math"):
                generate.validate_proj_switches(unsafe_flag)

            good = root / "good.so"
            good.write_bytes(
                make_elf_with_switches(["GNU C++11 -O3 -ffp-contract=off -fno-fast-math -fPIC"])
            )
            self.assertEqual(
                generate.validate_proj_switches(good),
                ["GNU C++11 -O3 -ffp-contract=off -fno-fast-math -fPIC"],
            )


if __name__ == "__main__":
    unittest.main()
