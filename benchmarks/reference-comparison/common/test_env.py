#!/usr/bin/env python3
"""Unit tests for pinned_catalog_snapshot in benchmarks/reference-comparison/common/env.sh."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

COMMON = Path(__file__).resolve().parent
ENV_SH = COMMON / "env.sh"


def write_fake_curl(bin_dir: Path, payload_file: Path, log_file: Path) -> None:
    """Install a mock curl executable that copies payload_file to its -o target."""
    script = bin_dir / "curl"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'echo "$@" >> {str(log_file)!r}\n'
        "out=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = '-o' ]; then\n"
        "    out=\"$2\"\n"
        "    shift 2\n"
        "  else\n"
        "    shift\n"
        "  fi\n"
        "done\n"
        f'cp {str(payload_file)!r} "$out"\n',
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def run_pinned_snapshot(work_dir: Path, bin_dir: Path, capture: str,
                        expected_sha: str, extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["BENCH_WORK"] = str(work_dir)
    env["BENCH_CORE"] = "0"
    env["SIDEREON_COMMIT"] = "test"
    env.pop("BENCH_CATALOG", None)
    if extra_env:
        env.update(extra_env)
    cmd = (
        f"source {str(ENV_SH)!r}; "
        f"pinned_catalog_snapshot {capture!r} {expected_sha!r}"
    )
    return subprocess.run(
        ["bash", "-c", cmd],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class PinnedCatalogSnapshotTest(unittest.TestCase):
    def test_corrupt_download_does_not_poison_cache_and_next_call_retries(self):
        capture = "20250109032139"
        good_payload = b"ISS (ZARYA)\n1 25544U 98067A   25009.00000000  .00000000  00000-0  00000-0 0  9990\n2 25544  51.6400 000.0000 0001000 000.0000 000.0000 15.50000000    10\n"
        bad_payload = b"<html><body>429 Too Many Requests</body></html>\n"
        expected_sha = hashlib.sha256(good_payload).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            bin_dir = root / "bin"
            bin_dir.mkdir()
            payload = root / "payload.bin"
            curl_log = root / "curl.log"
            write_fake_curl(bin_dir, payload, curl_log)

            cached = work / "downloads" / f"celestrak-active-{capture}.tle"
            part = Path(f"{cached}.part")
            source = Path(f"{cached}.source")

            # First attempt receives a corrupt body (e.g. HTTP 200 error HTML).
            payload.write_bytes(bad_payload)
            first = run_pinned_snapshot(work, bin_dir, capture, expected_sha)
            self.assertNotEqual(first.returncode, 0)
            self.assertFalse(cached.exists(), "corrupt snapshot must not be installed in cache")
            self.assertFalse(part.exists(), "temporary .part file must be removed on SHA-256 mismatch")
            self.assertFalse(source.exists(), ".source must not be written for a corrupt snapshot")

            # Second attempt receives the valid body and must retry curl and succeed.
            payload.write_bytes(good_payload)
            second = run_pinned_snapshot(work, bin_dir, capture, expected_sha)
            self.assertEqual(second.returncode, 0, msg=second.stderr)
            self.assertEqual(second.stdout.strip(), str(cached))
            self.assertEqual(cached.read_bytes(), good_payload)
            self.assertTrue(source.is_file())
            self.assertIn(f"sha256={expected_sha}", source.read_text(encoding="utf-8"))
            self.assertEqual(len(curl_log.read_text(encoding="utf-8").splitlines()), 2)

            # Third attempt uses the verified cache without calling curl again.
            third = run_pinned_snapshot(work, bin_dir, capture, expected_sha)
            self.assertEqual(third.returncode, 0, msg=third.stderr)
            self.assertEqual(len(curl_log.read_text(encoding="utf-8").splitlines()), 2)

    def test_empty_download_leaves_no_part_file(self):
        capture = "20250109032139"
        expected_sha = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            bin_dir = root / "bin"
            bin_dir.mkdir()
            payload = root / "payload.bin"
            payload.write_bytes(b"")
            curl_log = root / "curl.log"
            write_fake_curl(bin_dir, payload, curl_log)

            res = run_pinned_snapshot(work, bin_dir, capture, expected_sha)
            cached = work / "downloads" / f"celestrak-active-{capture}.tle"
            self.assertNotEqual(res.returncode, 0)
            self.assertFalse(cached.exists())
            self.assertFalse(Path(f"{cached}.part").exists())
            self.assertFalse(Path(f"{cached}.source").exists())


if __name__ == "__main__":
    unittest.main()
