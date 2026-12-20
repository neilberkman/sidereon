"""Unit tests for the shared timing, load-gating and agreement helpers."""

import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

COMMON_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(COMMON_DIR))
import measure  # noqa: E402


def hex_bits(value):
    return format(struct.unpack("<Q", struct.pack("<d", value))[0], "x")


def write_rows(path, rows):
    lines = [
        " ".join([field, *[hex_bits(value) for value in values]])
        for field, values in rows
    ]
    Path(path).write_text("\n".join(lines) + "\n")


class SummaryTests(unittest.TestCase):
    def test_single_value_series(self):
        stats = measure.summary([42])
        self.assertEqual(
            stats,
            {
                "n": 1,
                "median_ns": 42,
                "q1_ns": 42,
                "q3_ns": 42,
                "iqr_ns": 0,
                "min_ns": 42,
                "max_ns": 42,
            },
        )

    def test_multi_value_series(self):
        stats = measure.summary([50, 10, 30, 20, 40])
        self.assertEqual(stats["n"], 5)
        self.assertEqual(stats["median_ns"], 30)
        self.assertEqual(stats["q1_ns"], 20)
        self.assertEqual(stats["q3_ns"], 40)
        self.assertEqual(stats["iqr_ns"], 20)
        self.assertEqual(stats["min_ns"], 10)
        self.assertEqual(stats["max_ns"], 50)

    def test_empty_series_raises(self):
        with self.assertRaises(ValueError):
            measure.summary([])


class CompareTests(unittest.TestCase):
    def test_bit_identical_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.txt"
            act = Path(tmp) / "act.txt"
            rows = [("position_km", [1.0, -2.5, 0.0]), ("velocity_km_s", [-0.0, 7.5, 0.125])]
            write_rows(ref, rows)
            write_rows(act, rows)
            report = measure.compare(ref, act, require_bits=True)
            self.assertEqual(report["check"], "to_bits equality")
            self.assertTrue(report["bit_identical"])
            self.assertNotIn("failed", report)
            self.assertEqual(report["values"], 6)
            self.assertEqual(report["fields"]["position_km"]["differing_values"], 0)
            self.assertEqual(report["fields"]["velocity_km_s"]["max_ulp"], 0)

    def test_signed_zero_fails_bit_equality(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.txt"
            act = Path(tmp) / "act.txt"
            write_rows(ref, [("x", [0.0])])
            write_rows(act, [("x", [-0.0])])
            strict = measure.compare(ref, act, require_bits=True)
            self.assertFalse(strict["bit_identical"])
            self.assertTrue(strict["failed"])
            self.assertEqual(strict["fields"]["x"]["differing_values"], 1)
            self.assertEqual(strict["fields"]["x"]["max_abs_diff"], 0.0)
            self.assertEqual(strict["fields"]["x"]["max_ulp"], 1)

            relaxed = measure.compare(ref, act, require_bits=False)
            self.assertEqual(relaxed["check"], "largest difference per field")
            self.assertFalse(relaxed["bit_identical"])
            self.assertNotIn("failed", relaxed)

    def test_one_ulp_difference_is_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.txt"
            act = Path(tmp) / "act.txt"
            base = -12.5
            bumped = math.nextafter(base, -math.inf)
            write_rows(ref, [("v", [base])])
            write_rows(act, [("v", [bumped])])
            report = measure.compare(ref, act, require_bits=False)
            self.assertFalse(report["bit_identical"])
            self.assertEqual(report["fields"]["v"]["max_ulp"], 1)
            self.assertEqual(report["fields"]["v"]["max_abs_diff"], abs(base - bumped))

    def test_non_finite_values_always_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.txt"
            act = Path(tmp) / "act.txt"
            write_rows(ref, [("v", [float("nan")])])
            write_rows(act, [("v", [float("nan")])])
            report = measure.compare(ref, act, require_bits=False)
            self.assertFalse(report["bit_identical"])
            self.assertTrue(report["failed"])
            self.assertEqual(report["fields"]["v"]["non_finite_values"], 1)
            self.assertEqual(report["fields"]["v"]["max_abs_diff"], 0.0)
            json.dumps(report, allow_nan=False)

    def test_layout_mismatch_exits(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.txt"
            act = Path(tmp) / "act.txt"
            write_rows(ref, [("a", [1.0, 2.0])])
            write_rows(act, [("a", [1.0])])
            with self.assertRaises(SystemExit):
                measure.compare(ref, act, require_bits=True)

    def test_empty_outputs_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.txt"
            act = Path(tmp) / "act.txt"
            for content in ("", "position_km\n", "position_km 3ff0000000000000\nvelocity_km_s\n"):
                ref.write_text(content)
                act.write_text(content)
                for require_bits in (True, False):
                    with self.assertRaises(SystemExit):
                        measure.compare(ref, act, require_bits=require_bits)

    def test_finite_diff_overflow_fails_and_writes_valid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.txt"
            act = Path(tmp) / "act.txt"
            for ref_vals, act_vals in (
                ([1e308], [-1e308]),
                ([1.0, 1e308], [2.0, -1e308]),
                ([1e308, 1.0], [-1e308, 2.0]),
            ):
                write_rows(ref, [("v", ref_vals)])
                write_rows(act, [("v", act_vals)])
                for require_bits in (False, True):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        report = measure.compare(ref, act, require_bits=require_bits)
                    self.assertFalse(report["bit_identical"])
                    self.assertTrue(report["failed"])
                    self.assertEqual(report["fields"]["v"]["overflowed_diff_values"], 1)
                    self.assertIsNone(report["fields"]["v"]["max_abs_diff"])
                    self.assertGreater(report["fields"]["v"]["max_ulp"], 0)
                    json.dumps(report, allow_nan=False)
                    self.assertNotIn("Infinity", err.getvalue())
                    parsed_err = json.loads(err.getvalue())
                    self.assertIsNone(parsed_err["fields"]["v"]["max_abs_diff"])

                    out_path = Path(tmp) / "results.json"
                    payload = {
                        "row": "demo",
                        "cases": [{"name": "c", "agreement": {"orekit": report}, "timings": {}}],
                    }
                    with mock.patch.dict(os.environ, {"BENCH_SMOKE": "0"}):
                        with self.assertRaises(SystemExit):
                            measure.write(out_path, payload)
                    saved = json.loads(out_path.read_text())
                    self.assertTrue(saved["cases"][0]["agreement"]["orekit"]["failed"])
                    self.assertIsNone(saved["cases"][0]["agreement"]["orekit"]["fields"]["v"]["max_abs_diff"])


class MeasureCaseAndWriteTests(unittest.TestCase):
    def _fake_impl(self, script_path, value, extra_cols=()):
        script = (
            "import struct, sys\n"
            "warmup, reps, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]\n"
            f"cols = {list(extra_cols)!r}\n"
            "for i in range(reps):\n"
            "    row = [1000 + i * 10] + [c + i for c in cols]\n"
            "    print(' '.join(str(x) for x in row))\n"
            "if out != '-':\n"
            f"    bits = format(struct.unpack('<Q', struct.pack('<d', {value!r}))[0], 'x')\n"
            "    open(out, 'w').write(f'value {bits}\\n')\n"
        )
        Path(script_path).write_text(script)
        return lambda warmup, reps, out: [sys.executable, "-I", str(script_path), warmup, reps, out]

    def test_agreement_only_leaves_timings_empty_and_measure_preserves_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ref_cmd = self._fake_impl(work / "ref.py", 3.5, extra_cols=(200,))
            sid_cmd = self._fake_impl(work / "sid.py", 3.5)
            out_path = work / "results.json"

            with mock.patch.dict(os.environ, {"BENCH_CORE": "0", "BENCH_AGREEMENT_ONLY": "1"}), \
                    mock.patch.object(measure, "pinned", side_effect=lambda cmd: [str(x) for x in cmd]), \
                    mock.patch.object(measure, "wait_for_load", side_effect=AssertionError("must not poll load")):
                timings_a, outputs_a = measure.measure_case(
                    "case-1",
                    {"sidereon": sid_cmd, "orekit": ref_cmd},
                    warmup=5,
                    repetitions=4,
                    cold_runs=3,
                    work=work,
                    labels={"orekit": ["call", "residual_pass"]},
                    derived={"orekit": {"call_without_residual_pass": lambda row: row[0] - row[1]}},
                )
                self.assertEqual(timings_a, {})
                agreement_a = {"orekit": measure.compare(outputs_a["orekit"], outputs_a["sidereon"], True)}
                doc_a = {
                    "row": "demo",
                    "reference": {"library": "Orekit"},
                    "sidereon": {"version": "4.6.0"},
                    "inputs": {"n": 1},
                    "method": {"warm": "in-process"},
                    "host": {"cpus": 1},
                    "cases": [{"name": "case-1", "agreement": agreement_a, "timings": timings_a}],
                }
                measure.write(out_path, doc_a)

            saved_a = json.loads(out_path.read_text())
            self.assertEqual(saved_a["cases"][0]["timings"], {})
            self.assertTrue(saved_a["cases"][0]["agreement"]["orekit"]["bit_identical"])

            with mock.patch.dict(os.environ, {"BENCH_CORE": "0", "BENCH_AGREEMENT_ONLY": "0"}), \
                    mock.patch.object(measure, "pinned", side_effect=lambda cmd: [str(x) for x in cmd]), \
                    mock.patch.object(measure, "loadavg", return_value=[0.5, 0.4, 0.3]):
                timings_m, outputs_m = measure.measure_case(
                    "case-1",
                    {"sidereon": sid_cmd, "orekit": ref_cmd},
                    warmup=2,
                    repetitions=4,
                    cold_runs=2,
                    work=work,
                    labels={"orekit": ["call", "residual_pass"]},
                    derived={"orekit": {"call_without_residual_pass": lambda row: row[0] - row[1]}},
                )
                agreement_m = {"orekit": measure.compare(outputs_m["orekit"], outputs_m["sidereon"], True)}
                doc_m = {
                    "row": "demo",
                    "reference": {"library": "Orekit"},
                    "sidereon": {"version": "4.6.0"},
                    "inputs": {"n": 1},
                    "method": {"warm": "in-process"},
                    "host": {"cpus": 1},
                    "cases": [{"name": "case-1", "agreement": agreement_m, "timings": timings_m}],
                }
                measure.write(out_path, doc_m)

            saved_m = json.loads(out_path.read_text())
            self.assertTrue(set(saved_a.keys()).issubset(saved_m.keys()))
            self.assertTrue(set(saved_a["cases"][0].keys()).issubset(saved_m["cases"][0].keys()))
            self.assertEqual(saved_m["cases"][0]["agreement"], saved_a["cases"][0]["agreement"])
            orekit_warm = saved_m["cases"][0]["timings"]["orekit"]["warm"]
            self.assertEqual(orekit_warm["call"]["n"], 4)
            self.assertEqual(orekit_warm["residual_pass"]["n"], 4)
            self.assertEqual(orekit_warm["call_without_residual_pass"]["min_ns"], 800)
            self.assertEqual(saved_m["cases"][0]["timings"]["sidereon"]["cold"]["process"]["n"], 2)

    def test_smoke_and_agreement_only_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"BENCH_SMOKE": "1", "BENCH_AGREEMENT_ONLY": "1"}):
                with self.assertRaises(SystemExit):
                    measure.measure_case("c", {}, 1, 1, 1, tmp)

    def test_write_exits_on_failed_agreement_and_writes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "results.json"
            payload = {
                "row": "demo",
                "cases": [
                    {
                        "name": "c",
                        "agreement": {"orekit": {"bit_identical": False, "failed": True}},
                        "timings": {},
                    }
                ],
            }
            with mock.patch.dict(os.environ, {"BENCH_SMOKE": "0"}):
                with self.assertRaises(SystemExit):
                    measure.write(out_path, payload)
            self.assertTrue(out_path.exists())
            self.assertEqual(json.loads(out_path.read_text())["row"], "demo")

    def test_sidereon_requires_valid_commit_hash(self):
        root = COMMON_DIR.parents[2]
        for bad_commit in (None, "", "unknown", "5fcff301", "5FCFF301B860BAA5A94C49BA6056D1E5A1AB9D06"):
            env = {"RUST_TOOLCHAIN": "1.98.1"}
            if bad_commit is not None:
                env["SIDEREON_COMMIT"] = bad_commit
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(measure, "command_output", return_value="rustc 1.98.1"):
                with self.assertRaises(SystemExit):
                    measure.sidereon(root)

        good = "5fcff301b860baa5a94c49ba6056d1e5a1ab9d06"
        with mock.patch.dict(os.environ, {"RUST_TOOLCHAIN": "1.98.1", "SIDEREON_COMMIT": good}, clear=True), \
                mock.patch.object(measure, "command_output", return_value="rustc 1.98.1"):
            meta = measure.sidereon(root)
        self.assertEqual(meta["commit"], good)


def _write_executable(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _make_fake_jdk(jdk_dir, runtime_version, vendor, vendor_version):
    _write_executable(
        jdk_dir / "bin" / "java",
        "#!/bin/sh\n"
        "for arg in \"$@\"; do\n"
        "  case \"$arg\" in\n"
        "    -XshowSettings:properties)\n"
        f"      printf '    java.runtime.version = %s\\n    java.vendor = %s\\n    java.vendor.version = %s\\n' "
        f"'{runtime_version}' '{vendor}' '{vendor_version}' >&2\n"
        "      exit 0\n"
        "      ;;\n"
        "    -XX:+PrintCommandLineFlags)\n"
        "      printf '%s\\n' '-XX:ActiveProcessorCount=1' >&2\n"
        "      exit 0\n"
        "      ;;\n"
        "  esac\n"
        "done\n"
        "printf 'openjdk version \"21.0.13.1\"\\nOpenJDK Runtime Environment\\nOpenJDK 64-Bit Server VM\\n' >&2\n",
    )


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class OrekitEnvArgsTests(unittest.TestCase):
    def _source_env(self, *args):
        script = (
            "set -euo pipefail\n"
            "OREKIT_VERSION=13.1.10 HIPPARCHUS_VERSION=4.0.3 "
            "OREKIT_DATA_COMMIT=0000 TEMURIN_RELEASE=jdk-21.0.13.1+2 RUST_TOOLCHAIN=1.98.1\n"
            f'source "{COMMON_DIR / "orekit-env.sh"}" "$@"\n'
        )
        return subprocess.run(
            ["bash", "-c", script, "run.sh", *args],
            capture_output=True,
            text=True,
        )

    def _setup_sandbox(self, tmp):
        root = Path(tmp) / "repo"
        env_sh = root / "benchmarks/reference-comparison/common/orekit-env.sh"
        env_sh.parent.mkdir(parents=True)
        shutil.copy2(COMMON_DIR / "orekit-env.sh", env_sh)

        jars = Path(tmp) / "jars"
        jars.mkdir()
        jar_files = {
            "hipparchus-core-4.0.3.jar": b"hipparchus-core-stub",
            "orekit-13.1.10.jar": b"orekit-stub",
        }
        sums_lines = []
        for name, data in sorted(jar_files.items()):
            (jars / name).write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            sums_lines.append(f"{digest}  {name}")
        sums_path = root / "crates/sidereon-core/fixtures-generators/orekit_numerical_oracle/classpath.sha256"
        sums_path.parent.mkdir(parents=True)
        sums_path.write_text("\n".join(sums_lines) + "\n")

        remote = Path(tmp) / "orekit-data-remote"
        remote.mkdir()
        subprocess.run(["git", "init", "-q", str(remote)], check=True)
        (remote / "data.txt").write_text("v1\n")
        _git(remote, "add", "data.txt")
        _git(remote, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "v1")
        old_commit = _git(remote, "rev-parse", "HEAD")

        stale = Path(tmp) / "orekit-data-stale"
        subprocess.run(["git", "clone", "-q", str(remote), str(stale)], check=True)

        (remote / "data.txt").write_text("v2\n")
        _git(remote, "add", "data.txt")
        _git(remote, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "v2")
        new_commit = _git(remote, "rev-parse", "HEAD")

        no_net_bin = Path(tmp) / "no-net-bin"
        _write_executable(no_net_bin / "curl", "#!/bin/sh\necho unexpected curl >&2\nexit 1\n")

        return {
            "root": root,
            "env_sh": env_sh,
            "jars": jars,
            "remote": remote,
            "stale": stale,
            "old_commit": old_commit,
            "new_commit": new_commit,
            "no_net_bin": no_net_bin,
        }

    def _run_sandbox_env(self, sandbox, env_overrides, extra_script=""):
        base_env = {
            "PATH": f"{sandbox['no_net_bin']}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(sandbox["root"].parent),
            "OREKIT_VERSION": "13.1.10",
            "HIPPARCHUS_VERSION": "4.0.3",
            "OREKIT_DATA_COMMIT": sandbox["new_commit"],
            "OREKIT_DATA_URL": f"file://{sandbox['remote']}",
            "TEMURIN_RELEASE": "jdk-21.0.13.1+2",
            "RUST_TOOLCHAIN": "1.98.1",
            "BENCH_CORE": "0",
        }
        base_env.update(env_overrides)
        for key, value in list(base_env.items()):
            if value is None:
                del base_env[key]
        script = (
            "set -euo pipefail\n"
            f'source "{sandbox["env_sh"]}" --agreement-only\n'
            'printf "JAVA_HOME=%s\\nOREKIT_CP=%s\\nOREKIT_DATA=%s\\nSIDEREON_COMMIT=%s\\n" '
            '"$JAVA_HOME" "$OREKIT_CP" "$OREKIT_DATA" "$SIDEREON_COMMIT"\n'
            f"{extra_script}\n"
        )
        return subprocess.run(
            ["bash", "-c", script, "run.sh"],
            env=base_env,
            capture_output=True,
            text=True,
        )

    def test_help_exits_zero_before_env_checks(self):
        result = self._source_env("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--agreement-only", result.stderr)

    def test_unknown_flag_exits_two(self):
        result = self._source_env("--unknown-flag")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown argument", result.stderr)

    def test_preset_non_matching_or_non_temurin_java_home_falls_back_to_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._setup_sandbox(tmp)
            cache = Path(tmp) / "cache"
            cached_temurin = cache / "jdk-21.0.13.1+2"
            _make_fake_jdk(cached_temurin, "21.0.13.1+2-LTS", "Eclipse Adoptium", "Temurin-21.0.13.1+2")

            distro_jdk = Path(tmp) / "distro-jdk"
            _make_fake_jdk(distro_jdk, "17.0.9+9-LTS", "Red Hat, Inc.", "17.0.9+9")
            other_vendor_jdk = Path(tmp) / "other-vendor-jdk"
            _make_fake_jdk(other_vendor_jdk, "21.0.13.1+2-LTS", "Other Vendor", "Other-21.0.13.1+2")

            good_commit = "5fcff301b860baa5a94c49ba6056d1e5a1ab9d06"
            for preset in (distro_jdk, other_vendor_jdk):
                res = self._run_sandbox_env(sb, {
                    "BENCH_CACHE": str(cache),
                    "JAVA_HOME": str(preset),
                    "OREKIT_CP": f"{sb['jars']}/*",
                    "OREKIT_DATA": str(sb["remote"]),
                    "SIDEREON_COMMIT": good_commit,
                })
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn(f"JAVA_HOME={cached_temurin}\n", res.stdout)

    def test_non_temurin_vendor_rejected_without_temurin_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._setup_sandbox(tmp)
            cache = Path(tmp) / "cache"
            other_vendor_jdk = Path(tmp) / "other-vendor-jdk"
            _make_fake_jdk(other_vendor_jdk, "21.0.13.1+2-LTS", "Other Vendor", "Other-21.0.13.1+2")

            res = self._run_sandbox_env(sb, {
                "BENCH_CACHE": str(cache),
                "JAVA_HOME": str(other_vendor_jdk),
                "OREKIT_CP": f"{sb['jars']}/*",
                "OREKIT_DATA": str(sb["remote"]),
                "SIDEREON_COMMIT": "5fcff301b860baa5a94c49ba6056d1e5a1ab9d06",
            })
            self.assertNotEqual(res.returncode, 0)

    def test_stale_partial_and_preset_orekit_data_recover_into_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._setup_sandbox(tmp)
            temurin = Path(tmp) / "temurin"
            _make_fake_jdk(temurin, "21.0.13.1+2-LTS", "Eclipse Adoptium", "Temurin-21.0.13.1+2")
            good_commit = "5fcff301b860baa5a94c49ba6056d1e5a1ab9d06"

            # Interrupted fetch: .git exists but has no commits or HEAD.
            cache_partial = Path(tmp) / "cache-partial"
            partial_data = cache_partial / "orekit-data"
            subprocess.run(["git", "init", "-q", str(partial_data)], check=True)
            res_partial = self._run_sandbox_env(sb, {
                "BENCH_CACHE": str(cache_partial),
                "JAVA_HOME": str(temurin),
                "OREKIT_CP": f"{sb['jars']}/*",
                "OREKIT_DATA": None,
                "SIDEREON_COMMIT": good_commit,
            })
            self.assertEqual(res_partial.returncode, 0, res_partial.stderr)
            self.assertEqual(_git(partial_data, "rev-parse", "HEAD"), sb["new_commit"])

            # Stale cached commit with a stray untracked file.
            cache_stale = Path(tmp) / "cache-stale"
            stale_data = cache_stale / "orekit-data"
            shutil.copytree(sb["stale"], stale_data)
            (stale_data / "stray.tmp").write_text("leftover\n")
            res_stale = self._run_sandbox_env(sb, {
                "BENCH_CACHE": str(cache_stale),
                "JAVA_HOME": str(temurin),
                "OREKIT_CP": f"{sb['jars']}/*",
                "OREKIT_DATA": None,
                "SIDEREON_COMMIT": good_commit,
            })
            self.assertEqual(res_stale.returncode, 0, res_stale.stderr)
            self.assertEqual(_git(stale_data, "rev-parse", "HEAD"), sb["new_commit"])
            self.assertEqual(_git(stale_data, "status", "--porcelain"), "")

            # Pre-set OREKIT_DATA at the wrong commit falls back to cache.
            res_preset = self._run_sandbox_env(sb, {
                "BENCH_CACHE": str(cache_stale),
                "JAVA_HOME": str(temurin),
                "OREKIT_CP": f"{sb['jars']}/*",
                "OREKIT_DATA": str(sb["stale"]),
                "SIDEREON_COMMIT": good_commit,
            })
            self.assertEqual(res_preset.returncode, 0, res_preset.stderr)
            self.assertIn(f"OREKIT_DATA={stale_data}\n", res_preset.stdout)

    def test_missing_or_broken_git_checkout_requires_valid_sidereon_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._setup_sandbox(tmp)
            temurin = Path(tmp) / "temurin"
            _make_fake_jdk(temurin, "21.0.13.1+2-LTS", "Eclipse Adoptium", "Temurin-21.0.13.1+2")
            base = {
                "BENCH_CACHE": str(Path(tmp) / "cache"),
                "JAVA_HOME": str(temurin),
                "OREKIT_CP": f"{sb['jars']}/*",
                "OREKIT_DATA": str(sb["remote"]),
            }

            # No .git directory and no SIDEREON_COMMIT.
            res_missing = self._run_sandbox_env(sb, {**base, "SIDEREON_COMMIT": None})
            self.assertNotEqual(res_missing.returncode, 0)
            self.assertIn("SIDEREON_COMMIT", res_missing.stderr)

            # Broken worktree gitfile pointing to a missing path.
            (sb["root"] / ".git").write_text("gitdir: /nonexistent/worktree/gitdir\n")
            res_broken = self._run_sandbox_env(sb, {**base, "SIDEREON_COMMIT": None})
            self.assertNotEqual(res_broken.returncode, 0)
            self.assertIn("SIDEREON_COMMIT", res_broken.stderr)

            # Invalid SIDEREON_COMMIT values are rejected.
            for bad in ("unknown", "5fcff301"):
                res_bad = self._run_sandbox_env(sb, {**base, "SIDEREON_COMMIT": bad})
                self.assertNotEqual(res_bad.returncode, 0)

            # Valid explicit 40-hex SIDEREON_COMMIT succeeds outside git.
            good = "5fcff301b860baa5a94c49ba6056d1e5a1ab9d06"
            res_good = self._run_sandbox_env(sb, {**base, "SIDEREON_COMMIT": good})
            self.assertEqual(res_good.returncode, 0, res_good.stderr)
            self.assertIn(f"SIDEREON_COMMIT={good}\n", res_good.stdout)


if __name__ == "__main__":
    unittest.main()
