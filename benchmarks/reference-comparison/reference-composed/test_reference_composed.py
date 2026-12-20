"""Verification tests for the reference-composed comparison harness.

Covers:
1. Exact binary64 hex encoding, ULP distance, independent max-ULP vs max-physical-diff
   tracking, and row/event count mismatch detection in all_bit_equal.
2. Environment-pin rejection tests for every pinned reference (RTKLIB SPP and media,
   PROJ/pyproj, GDAL 3.10.3 driver + shim + libgdal path, Skyfield/NumPy/sgp4,
   Orekit -Xbatch and jar SHA-256 checksums).
3. Fresh-host build isolation (run.sh never invokes generate_geodetic_proj.sh and pins
   SHA-256 digests for PROJ/pyproj/SQLite and Orekit/Hipparchus jars).
4. Ordinary Step 1.3 invocation of rasterio's bundled libgdal bilinear kernel.
5. Warm timing harness (in-process RTKLIB --bench-repeat, vectorized Python helpers,
   border clamping, and Rust compute-only warm loops).
6. End-to-end 1-ULP sensitivity tests on both Chain 1 and Chain 2.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import bench  # noqa: E402
import compare  # noqa: E402
import hexfloat  # noqa: E402
import ref_step3_terrain  # noqa: E402
from hexfloat import f64_to_hex, hex_to_f64, ulp_distance  # noqa: E402


def bump_hex_1ulp(word: str) -> str:
    val = hex_to_f64(word)
    bumped = math.nextafter(val, math.inf)
    out = f64_to_hex(bumped)
    assert ulp_distance(word, out) == 1
    return out


class BitComparisonUnitTests(unittest.TestCase):
    def test_hexfloat_encode_decode_and_signed_zero(self) -> None:
        for val in (0.0, -0.0, 1.0, -1.0, 1e-320, 1575420000.0, math.pi):
            word = f64_to_hex(val)
            self.assertEqual(len(word), 16)
            self.assertEqual(f64_to_hex(hex_to_f64(word)), word)
        self.assertEqual(ulp_distance(f64_to_hex(0.0), f64_to_hex(0.0)), 0)
        self.assertEqual(ulp_distance(f64_to_hex(0.0), f64_to_hex(-0.0)), 1)
        one = f64_to_hex(1.0)
        one_next = f64_to_hex(math.nextafter(1.0, math.inf))
        self.assertEqual(ulp_distance(one, one_next), 1)
        sub = f64_to_hex(5e-324)
        self.assertEqual(ulp_distance(f64_to_hex(0.0), sub), 1)

    def test_compare_hex_series_detects_single_ulp(self) -> None:
        a = f64_to_hex(12345.6789)
        b = bump_hex_1ulp(a)
        res = compare.compare_hex_series([("case 0", a, b)], "m")
        self.assertEqual(res["compared"], 1)
        self.assertEqual(res["bit_equal"], 0)
        self.assertEqual(res["mismatches"], 1)
        self.assertEqual(res["max_ulp"], 1)
        self.assertGreater(res["max_abs_diff"], 0.0)
        self.assertEqual(res["worst_case"]["case"], "case 0")
        self.assertEqual(res["worst_abs_diff_case"]["case"], "case 0")

    def test_compare_hex_series_tracks_max_abs_diff_and_max_ulp_independently(self) -> None:
        # Case 0 has a large physical difference (4.42e-8) and moderate ULP distance;
        # Case 1 has a tiny physical difference (4.88e-71) near zero with huge ULP distance.
        p0_a, p0_b = f64_to_hex(6.252469e-7), f64_to_hex(6.694627e-7)
        p1_a, p1_b = f64_to_hex(1e-272), f64_to_hex(4.880602208866333e-71)
        expected_abs = abs(hex_to_f64(p0_a) - hex_to_f64(p0_b))
        expected_ulp = ulp_distance(p1_a, p1_b)
        self.assertGreater(expected_ulp, ulp_distance(p0_a, p0_b))

        for order in (
            [("large_phys", p0_a, p0_b), ("large_ulp", p1_a, p1_b)],
            [("large_ulp", p1_a, p1_b), ("large_phys", p0_a, p0_b)],
        ):
            res = compare.compare_hex_series(order, "probability")
            self.assertEqual(res["max_ulp"], expected_ulp)
            self.assertEqual(res["max_abs_diff"], expected_abs)
            self.assertEqual(res["worst_case"]["case"], "large_ulp")
            self.assertEqual(res["worst_abs_diff_case"]["case"], "large_phys")
            self.assertEqual(res["worst_abs_diff_case"]["abs_diff"], expected_abs)

    def test_all_bit_equal_rejects_count_and_key_mismatches(self) -> None:
        h = f64_to_hex(12.345)
        ref_geo = {
            "epochs": [
                {"epoch_index": 0, "lon_deg_bits": h, "lat_deg_bits": h, "alt_m_bits": h},
                {"epoch_index": 1, "lon_deg_bits": h, "lat_deg_bits": h, "alt_m_bits": h},
            ]
        }
        same = compare.compare_step2_geodetic(ref_geo, ref_geo)
        self.assertTrue(compare.all_bit_equal(same))

        dropped = compare.compare_step2_geodetic(ref_geo, {"epochs": [ref_geo["epochs"][0]]})
        self.assertFalse(compare.all_bit_equal(dropped))

        disjoint = compare.compare_step2_geodetic(
            ref_geo,
            {
                "epochs": [
                    ref_geo["epochs"][0],
                    {"epoch_index": 2, "lon_deg_bits": h, "lat_deg_bits": h, "alt_m_bits": h},
                ]
            },
        )
        self.assertFalse(compare.all_bit_equal(disjoint))


class FreshHostAndChecksumTests(unittest.TestCase):
    def test_run_sh_isolated_proj_build_and_pinned_digests(self) -> None:
        run_sh = (HERE / "run.sh").read_text()
        non_comment = "\n".join(
            line for line in run_sh.splitlines() if not line.lstrip().startswith("#")
        )
        self.assertNotIn(
            "generate_geodetic_proj.sh",
            non_comment,
            "run.sh must build PROJ/pyproj in WORK_DIR without invoking generate_geodetic_proj.sh",
        )
        self.assertNotIn(
            "generate_geodetic_proj.py",
            non_comment,
            "run.sh must never run generate_geodetic_proj.py against the repo fixture",
        )
        for digest in (
            "91a3695a004ea28db0448a34460bed4cc3b130e5c7d74339ec999efdab0e547d",
            "44aa7c704c2b7d8fb3d483bbf75af6cb2350d30a63b144279a09b75fead501bf",
            "1d9c4569215c99f8e8e1c4a8aa405a89105de45bb1ce010a6bfba9dfa74049e8",
            *hexfloat.OREKIT_JAR_SHA256.values(),
        ):
            self.assertIn(digest, non_comment)


class EnvironmentRejectionTests(unittest.TestCase):
    """When run.sh sets WORK_DIR/ORDINARY_PY, verify pinned scripts reject unpinned envs."""

    def test_pinned_rtklib_binaries_have_no_platform_libm_and_record_switches(self) -> None:
        work_dir_s = os.environ.get("WORK_DIR")
        if not work_dir_s:
            self.skipTest("WORK_DIR not set")
        bin_dir = Path(work_dir_s) / "bin"
        for name in ("ref_step1_rtklib_spp-pinned", "ref_step5_rtklib_media-pinned"):
            meta = hexfloat.verify_pinned_rtklib_binary(bin_dir / name, ROOT)
            self.assertGreater(meta["recorded_switches_count"], 0)
            self.assertIn("portable_tan", meta["verified_portable_symbols"])
        for name in ("ref_step1_rtklib_spp-ordinary", "ref_step5_rtklib_media-ordinary"):
            with self.assertRaises(hexfloat.EnvironmentMismatch):
                hexfloat.verify_pinned_rtklib_binary(bin_dir / name, ROOT)

    def test_pinned_rtklib_spp_rejects_ordinary_binary(self) -> None:
        ordinary_py = os.environ.get("ORDINARY_PY")
        work_dir = os.environ.get("WORK_DIR")
        data_dir = os.environ.get("DATA_DIR")
        if not (ordinary_py and work_dir and data_dir):
            self.skipTest("ORDINARY_PY, WORK_DIR, and DATA_DIR not set")
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    ordinary_py,
                    str(HERE / "ref_step1_spp.py"),
                    "--obs",
                    str(Path(data_dir) / "WTZR00DEU_R_20201770000_01D_30S_MO.rnx"),
                    "--nav",
                    str(ROOT / "crates/sidereon-core/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"),
                    "--config",
                    str(HERE / "config.json"),
                    "--spp-bin",
                    str(Path(work_dir) / "bin" / "ref_step1_rtklib_spp-ordinary"),
                    "--out",
                    str(Path(tmp) / "out.json"),
                    "--mode",
                    "pinned",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, "pinned RTKLIB SPP accepted ordinary binary")

    def test_pinned_rtklib_media_rejects_ordinary_binary(self) -> None:
        ordinary_py = os.environ.get("ORDINARY_PY")
        work_dir = os.environ.get("WORK_DIR")
        data_dir = os.environ.get("DATA_DIR")
        if not (ordinary_py and work_dir and data_dir):
            self.skipTest("ORDINARY_PY, WORK_DIR, and DATA_DIR not set")
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    ordinary_py,
                    str(HERE / "ref_step5_media.py"),
                    "--step2",
                    str(Path(work_dir) / "pinned-ref-c1" / "step2_geodetic.json"),
                    "--step4",
                    str(Path(work_dir) / "pinned-ref-c1" / "step4_passes.json"),
                    "--ionex",
                    str(Path(data_dir) / "CODG1770.20I"),
                    "--config",
                    str(HERE / "config.json"),
                    "--media-bin",
                    str(Path(work_dir) / "bin" / "ref_step5_rtklib_media-ordinary"),
                    "--out",
                    str(Path(tmp) / "out.json"),
                    "--mode",
                    "pinned",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, "pinned RTKLIB media accepted ordinary binary")

    def test_pinned_gdal_driver_switches_and_rejections(self) -> None:
        ordinary_py = os.environ.get("ORDINARY_PY")
        work_dir = os.environ.get("WORK_DIR")
        data_dir = os.environ.get("DATA_DIR")
        portable_shim = os.environ.get("PORTABLE_SHIM")
        libgdal_real = os.environ.get("LIBGDAL_REAL")
        if not (ordinary_py and work_dir and data_dir and portable_shim and libgdal_real):
            self.skipTest("GDAL pin env vars not set")
        gdal_bin = Path(work_dir) / "bin" / "ref_step3_gdal_dted"
        tile = Path(data_dir) / "dted" / "n49_e012_1arc_v3.dt2"
        step2 = Path(work_dir) / "pinned-ref-c1" / "step2_geodetic.json"
        switches = hexfloat.verify_elf_switches(gdal_bin)
        self.assertGreater(len(switches), 0)

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            no_preload = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
            # 1) Wrapper rejects missing LD_PRELOAD shim
            proc = subprocess.run(
                [
                    ordinary_py,
                    str(HERE / "ref_step3_terrain.py"),
                    "--input",
                    str(step2),
                    "--tile",
                    str(tile),
                    "--out",
                    str(tmp / "out.json"),
                    "--mode",
                    "pinned",
                    "--gdal-bin",
                    str(gdal_bin),
                    "--libgdal",
                    libgdal_real,
                ],
                capture_output=True,
                text=True,
                env=no_preload,
            )
            self.assertNotEqual(proc.returncode, 0, "pinned GDAL wrapper accepted missing shim")

            # 2) Direct C binary rejects missing LD_PRELOAD shim
            c_env = dict(no_preload)
            c_env["DTED_APPLY_PIXEL_IS_POINT"] = "FALSE"
            c_env["PORTABLE_MATH_COUNTS_FILE"] = str(tmp / "counts")
            proc2 = subprocess.run(
                [str(gdal_bin), str(tile), libgdal_real],
                input="",
                capture_output=True,
                text=True,
                env=c_env,
            )
            self.assertNotEqual(proc2.returncode, 0, "pinned GDAL C binary accepted missing shim")

            # 3) Direct C binary rejects expected libgdal path mismatch
            rio_libgdal, _, _ = ref_step3_terrain.find_rasterio_libgdal()
            shim_env = dict(c_env)
            shim_env["LD_PRELOAD"] = portable_shim
            proc3 = subprocess.run(
                [str(gdal_bin), str(tile), str(rio_libgdal)],
                input="",
                capture_output=True,
                text=True,
                env=shim_env,
            )
            self.assertNotEqual(proc3.returncode, 0, "pinned GDAL C binary accepted mismatched libgdal")

            # 4) Wrapper rejects unpinned rasterio libgdal even with LD_PRELOAD set
            proc4 = subprocess.run(
                [
                    ordinary_py,
                    str(HERE / "ref_step3_terrain.py"),
                    "--input",
                    str(step2),
                    "--tile",
                    str(tile),
                    "--out",
                    str(tmp / "out2.json"),
                    "--mode",
                    "pinned",
                    "--gdal-bin",
                    str(gdal_bin),
                    "--libgdal",
                    str(rio_libgdal),
                ],
                capture_output=True,
                text=True,
                env=shim_env,
            )
            self.assertNotEqual(proc4.returncode, 0, "pinned GDAL wrapper accepted unpinned libgdal")

    def test_pinned_proj_rejects_ordinary_env(self) -> None:
        ordinary_py = os.environ.get("ORDINARY_PY")
        work_dir = os.environ.get("WORK_DIR")
        if not ordinary_py or not work_dir:
            self.skipTest("ORDINARY_PY and WORK_DIR not set")
        step1 = Path(work_dir) / "pinned-ref-c1" / "step1_spp.json"
        if not step1.is_file():
            self.skipTest("step1 output not present yet")
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    ordinary_py,
                    str(HERE / "ref_step2_proj.py"),
                    "--input",
                    str(step1),
                    "--out",
                    str(Path(tmp) / "out.json"),
                    "--mode",
                    "pinned",
                ],
                capture_output=True,
                text=True,
                env={k: v for k, v in os.environ.items() if k != "LD_PRELOAD"},
            )
            self.assertNotEqual(proc.returncode, 0, "pinned PROJ script accepted unpinned pyproj")

    def test_pinned_skyfield_rejects_ordinary_env(self) -> None:
        ordinary_py = os.environ.get("ORDINARY_PY")
        work_dir = os.environ.get("WORK_DIR")
        data_dir = os.environ.get("DATA_DIR")
        if not ordinary_py or not work_dir or not data_dir:
            self.skipTest("ORDINARY_PY, WORK_DIR, and DATA_DIR not set")
        step2 = Path(work_dir) / "pinned-ref-c1" / "step2_geodetic.json"
        if not step2.is_file():
            self.skipTest("step2 output not present yet")
        tle = Path(data_dir) / "celestrak-stations-20200702.tle"
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    ordinary_py,
                    str(HERE / "ref_step4_skyfield_passes.py"),
                    "--step2",
                    str(step2),
                    "--tle",
                    str(tle),
                    "--config",
                    str(HERE / "config.json"),
                    "--out",
                    str(Path(tmp) / "out.json"),
                    "--mode",
                    "pinned",
                ],
                capture_output=True,
                text=True,
                env={k: v for k, v in os.environ.items() if k not in ("LD_PRELOAD", "PYTHONPATH")},
            )
            self.assertNotEqual(proc.returncode, 0, "pinned Skyfield script accepted unpinned env")

    def test_pinned_orekit_rejects_missing_xbatch_and_tampered_jar(self) -> None:
        ordinary_py = os.environ.get("ORDINARY_PY")
        work_dir = os.environ.get("WORK_DIR")
        orekit_cp = os.environ.get("OREKIT_CP")
        if not (ordinary_py and work_dir and orekit_cp):
            self.skipTest("ORDINARY_PY, WORK_DIR, and OREKIT_CP not set")
        classes = Path(work_dir) / "classes"
        if not (classes / "RefStep3OrekitPc.class").is_file():
            self.skipTest("RefStep3OrekitPc.class not built")
        verified = hexfloat.verify_orekit_classpath(orekit_cp)
        self.assertEqual(len(verified), len(hexfloat.OREKIT_JAR_SHA256))

        java_home = os.environ.get("JAVA_HOME")
        java_bin = str(Path(java_home) / "bin" / "java") if java_home else "java"
        proc = subprocess.run(
            [java_bin, "-cp", f"{classes}:{orekit_cp}", "RefStep3OrekitPc", "pinned"],
            input="",
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0, "pinned Orekit accepted run without -Xbatch")

        step2 = Path(work_dir) / "pinned-ref-c2" / "chain2_step2_tca.json"
        if not step2.is_file():
            self.skipTest("chain2_step2_tca.json not present yet")
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            jar_dir = tmp / "jars"
            jar_dir.mkdir()
            cp_parent = Path(orekit_cp.split(os.pathsep)[0].rstrip("*").rstrip("/"))
            for jar in cp_parent.glob("*.jar"):
                shutil.copy2(jar, jar_dir / jar.name)
            tampered = jar_dir / "orekit-13.1.10.jar"
            with tampered.open("ab") as handle:
                handle.write(b"\x00")
            proc2 = subprocess.run(
                [
                    ordinary_py,
                    str(HERE / "ref_chain2_step3_orekit.py"),
                    "--step2",
                    str(step2),
                    "--config",
                    str(HERE / "config.json"),
                    "--classes",
                    str(classes),
                    "--orekit-cp",
                    f"{jar_dir}/*",
                    "--out",
                    str(tmp / "out.json"),
                    "--mode",
                    "pinned",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc2.returncode, 0, "pinned Orekit accepted tampered jar SHA-256")


class OrdinaryStep3GdalTests(unittest.TestCase):
    def test_ordinary_step3_invokes_bundled_gdal_bilinear_and_exposes_fma(self) -> None:
        ordinary_py = os.environ.get("ORDINARY_PY")
        work_dir_s = os.environ.get("WORK_DIR")
        data_dir_s = os.environ.get("DATA_DIR")
        if not (ordinary_py and work_dir_s and data_dir_s):
            self.skipTest("ORDINARY_PY, WORK_DIR, and DATA_DIR not set")
        work_dir = Path(work_dir_s)
        step2_full = json.loads((work_dir / "ordinary-ref-c1" / "step2_geodetic.json").read_text())
        sid_iso3 = json.loads((work_dir / "attribution" / "sid_iso_ord_step3.json").read_text())
        sid_by = {r["epoch_index"]: r["terrain_height_m_bits"] for r in sid_iso3["epochs"]}
        tile = Path(data_dir_s) / "dted" / "n49_e012_1arc_v3.dt2"

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            subset = tmp / "step2_sub.json"
            out = tmp / "step3_sub.json"
            subset.write_text(json.dumps({"epochs": step2_full["epochs"][:25]}))
            subprocess.run(
                [
                    ordinary_py,
                    str(HERE / "ref_step3_terrain.py"),
                    "--input",
                    str(subset),
                    "--tile",
                    str(tile),
                    "--out",
                    str(out),
                    "--mode",
                    "ordinary",
                ],
                check=True,
            )
            res = json.loads(out.read_text())
            self.assertIn("GDALRasterInterpolateAtPoint(GRIORA_Bilinear)", res["environment"]["interpolation"])
            mismatches = sum(
                1 for row in res["epochs"] if row["terrain_height_m_bits"] != sid_by[row["epoch_index"]]
            )
            self.assertGreater(
                mismatches,
                0,
                "ordinary GDAL 3.12.2 bilinear must expose FMA differences rather than 0-ULP Python clone",
            )


class WarmTimingHarnessTests(unittest.TestCase):
    def test_bench_vectorized_helpers_and_border_clamping(self) -> None:
        import numpy as np
        from affine import Affine

        band = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)
        inv = Affine(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        # Interior midpoint (px=1.0, ln=1.0 -> x=0.5, y=0.5) => mean 25.0;
        # Out-of-bounds points (-0.2, -0.2) and (3.0, 3.0) must clamp to edge postings [10, 40].
        lons = np.array([1.0, -0.2, 3.0], dtype=np.float64)
        lats = np.array([1.0, -0.2, 3.0], dtype=np.float64)
        vals = bench.eval_step3_terrain_vec(band, inv, lons, lats)
        self.assertAlmostEqual(float(vals[0]), 25.0, places=12)
        self.assertEqual(float(vals[1]), 10.0)
        self.assertEqual(float(vals[2]), 40.0)

        self.assertEqual(bench.select_complete_pass_indices([0, 1, 2, 0, 1, 2]), [0, 1, 2, 3, 4, 5])
        self.assertEqual(bench.select_complete_pass_indices([1, 2, 0, 1, 2, 0, 1]), [2, 3, 4])

    def test_rtklib_in_process_bench_mode_and_vectorized_chain2(self) -> None:
        work_dir_s = os.environ.get("WORK_DIR")
        data_dir_s = os.environ.get("DATA_DIR")
        if not (work_dir_s and data_dir_s):
            self.skipTest("WORK_DIR and DATA_DIR not set")
        work_dir = Path(work_dir_s)
        data_dir = Path(data_dir_s)
        config = json.loads((HERE / "config.json").read_text())
        c1 = config["chain1"]

        # RTKLIB Step 1.5 --bench-warmup / --bench-repeat runs in-process without IONEX re-reads.
        step2 = json.loads((work_dir / "ordinary-ref-c1" / "step2_geodetic.json").read_text())
        step4 = json.loads((work_dir / "ordinary-ref-c1" / "step4_passes.json").read_text())
        st = step2["epochs"][0]
        sample_lines = []
        for ev in step4["events"][:3]:
            y, mo, da, hr, mn = ev["utc_civil"]
            sample_lines.append(
                f"epoch {y} {mo} {da} {hr} {mn} {ev['utc_sec_bits']} "
                f"{ev['azimuth_deg_bits']} {ev['elevation_deg_bits']}\n"
            )
        proc = subprocess.run(
            [
                str(work_dir / "bin" / "ref_step5_rtklib_media-ordinary"),
                str(data_dir / "CODG1770.20I"),
                st["lat_deg_bits"],
                st["lon_deg_bits"],
                st["alt_m_bits"],
                c1["relative_humidity_bits"],
                c1["carrier_hz_bits"],
                "--bench-warmup",
                "1",
                "--bench-repeat",
                "2",
            ],
            input="".join(sample_lines),
            text=True,
            capture_output=True,
            check=True,
        )
        media_doc = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(media_doc["count"], 3)
        self.assertEqual(len(media_doc["samples_s"]), 2)
        self.assertGreaterEqual(media_doc["load_s"], 0.0)

        # RTKLIB Step 1.1 --bench-warmup / --bench-repeat runs in-process without RINEX re-reads.
        with tempfile.TemporaryDirectory() as tmp_s:
            out_path = Path(tmp_s) / "spp_bench.json"
            subprocess.run(
                [
                    str(work_dir / "bin" / "ref_step1_rtklib_spp-ordinary"),
                    str(data_dir / "WTZR00DEU_R_20201770000_01D_30S_MO.rnx"),
                    str(ROOT / "crates/sidereon-core/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"),
                    c1["spp_mode"],
                    c1["spp_elevation_mask_deg_bits"],
                    str(out_path),
                    "--bench-warmup",
                    "0",
                    "--bench-repeat",
                    "1",
                ],
                check=True,
            )
            spp_doc = json.loads(out_path.read_text())
            self.assertEqual(spp_doc["solved_epochs"], 2880)
            self.assertEqual(len(spp_doc["samples_s"]), 1)
            self.assertGreater(spp_doc["load_s"], 0.0)

        # Vectorized Step 1.2 (pyproj) and Step 1.4 (Skyfield) helpers.
        import numpy as np
        import pyproj
        from skyfield import sgp4lib
        from skyfield.api import EarthSatellite, load, wgs84
        from skyfield.constants import DAY_S
        from ref_step4_skyfield_passes import parse_tle_catalog

        step1_ord = json.loads((work_dir / "ordinary-ref-c1" / "step1_spp.json").read_text())
        solved = [ep for ep in step1_ord["epochs"] if ep["status"] == 1][:10]
        xs = np.array([hex_to_f64(ep["position_m_bits"][0]) for ep in solved], dtype=np.float64)
        ys = np.array([hex_to_f64(ep["position_m_bits"][1]) for ep in solved], dtype=np.float64)
        zs = np.array([hex_to_f64(ep["position_m_bits"][2]) for ep in solved], dtype=np.float64)
        tr = pyproj.Transformer.from_crs(
            pyproj.CRS.from_epsg(4978), pyproj.CRS.from_epsg(4979), always_xy=True
        )
        lons, lats, alts = bench.eval_step2_geodetic_vec(tr, xs, ys, zs)
        self.assertEqual(lons.shape, (10,))
        self.assertEqual(f64_to_hex(float(lons[0])), st["lon_deg_bits"])
        self.assertEqual(f64_to_hex(float(lats[0])), st["lat_deg_bits"])
        self.assertEqual(f64_to_hex(float(alts[0])), st["alt_m_bits"])

        cat = parse_tle_catalog(data_dir / "celestrak-stations-20200702.tle")
        ts = load.timescale(builtin=True)
        topos = wgs84.latlon(float(lats[0]), float(lons[0]), elevation_m=float(alts[0]))
        t0w = ts.utc(*c1["pass_window_utc"]["start"])
        t1w = ts.utc(*c1["pass_window_utc"]["end"])
        sats = [EarthSatellite(cat[n][1], cat[n][2], ts=ts) for n in c1["satellites"]]
        orig_find_maxima = sgp4lib.find_maxima
        pass_res = bench.eval_step4_passes_vec(
            sats, topos, t0w, t1w, hex_to_f64(c1["elevation_mask_deg_bits"])
        )
        self.assertIs(sgp4lib.find_maxima, orig_find_maxima)
        self.assertEqual(sum(len(item[0]) for item in pass_res), len(step4["events"]))

        # Vectorized Chain 2 helper uses SatrecArray and returns raw numeric arrays (no hex strings).
        c2 = config["chain2"]
        pair_tles = [(n, cat[n][1], cat[n][2]) for n in c2["satellites"][:2]]
        s0 = (hex_to_f64(c2["window_utc_jd"]["start"][0]), hex_to_f64(c2["window_utc_jd"]["start"][1]))
        t0 = ts._utc_jd(*s0)
        t1 = ts._utc_jd(s0[0], s0[1] + 2.0 / 24.0)
        jd0 = np.full(3, s0[0], dtype=np.float64)
        jd1 = s0[1] + (np.arange(3, dtype=np.float64) * 3600.0) / DAY_S
        r_grid, v_grid, batches = bench.eval_chain2_steps12_vec(pair_tles, ts, t0, t1, jd0, jd1)
        self.assertEqual(r_grid.shape, (2, 3, 3))
        self.assertEqual(v_grid.shape, (2, 3, 3))
        self.assertGreater(len(batches), 0)
        self.assertIsInstance(batches[0][0], np.ndarray)

        # Rust warm --repeat path runs compute_chain2 without JSON serialization inside the loop.
        rust_bin_s = os.environ.get("RUST_BIN_DIR")
        if rust_bin_s:
            with tempfile.TemporaryDirectory() as tmp_s:
                tmp = Path(tmp_s)
                small_cfg = json.loads(json.dumps(config))
                small_cfg["chain2"]["satellites"] = c2["satellites"][:2]
                small_cfg_path = tmp / "small_c2.json"
                small_cfg_path.write_text(json.dumps(small_cfg))
                timings_path = tmp / "c2_timings.json"
                subprocess.run(
                    [
                        str(Path(rust_bin_s) / "sidereon_close_approach"),
                        "--config",
                        str(small_cfg_path),
                        "--tle",
                        str(data_dir / "celestrak-stations-20200702.tle"),
                        "--out",
                        str(tmp / "out.json"),
                        "--repeat",
                        "2",
                        "--timings",
                        str(timings_path),
                    ],
                    check=True,
                )
                tdoc = json.loads(timings_path.read_text())
                self.assertEqual(len(tdoc["samples_s"]), 2)
                self.assertGreater(tdoc["samples_s"][0], 0.0)


class SensitivityOneUlpTests(unittest.TestCase):
    """Move one original binary64 input by 1 ULP and assert the comparison reports differences."""

    def test_chain1_and_chain2_one_ulp_sensitivity(self) -> None:
        work_dir_s = os.environ.get("WORK_DIR")
        data_dir_s = os.environ.get("DATA_DIR")
        rust_bin_s = os.environ.get("RUST_BIN_DIR")
        if not (work_dir_s and data_dir_s and rust_bin_s):
            self.skipTest("WORK_DIR, DATA_DIR, and RUST_BIN_DIR not set")
        work_dir = Path(work_dir_s)
        data_dir = Path(data_dir_s)
        rust_bin = Path(rust_bin_s)

        base_c1 = json.loads((work_dir / "sid-c1.json").read_text())
        base_c2 = json.loads((work_dir / "sid-c2.json").read_text())
        config = json.loads((HERE / "config.json").read_text())

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)

            # Chain 1: move one original input (carrier_hz) by exactly 1 ULP.
            c1_cfg = json.loads(json.dumps(config))
            orig_freq = c1_cfg["chain1"]["carrier_hz_bits"]
            c1_cfg["chain1"]["carrier_hz_bits"] = bump_hex_1ulp(orig_freq)
            c1_cfg_path = tmp / "config_c1_1ulp.json"
            c1_cfg_path.write_text(json.dumps(c1_cfg))
            c1_out = tmp / "sid_c1_1ulp.json"

            subprocess.run(
                [
                    str(rust_bin / "sidereon_station_passes"),
                    "--config",
                    str(c1_cfg_path),
                    "--obs",
                    str(data_dir / "WTZR00DEU_R_20201770000_01D_30S_MO.rnx"),
                    "--nav",
                    str(ROOT / "crates/sidereon-core/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"),
                    "--dted-dir",
                    str(data_dir / "dted"),
                    "--tle",
                    str(data_dir / "celestrak-stations-20200702.tle"),
                    "--ionex",
                    str(data_dir / "CODG1770.20I"),
                    "--out",
                    str(c1_out),
                ],
                check=True,
            )
            pert_c1 = json.loads(c1_out.read_text())
            c1_diff = compare.compare_step5_media(base_c1["step5_media"], pert_c1["step5_media"])
            self.assertEqual(c1_diff["fields"]["iono_l1_m"]["mismatches"], c1_diff["events_common"])
            self.assertGreater(c1_diff["fields"]["iono_l1_m"]["max_ulp"], 0)

            # Chain 2a: move hard_body_radius_km by exactly 1 ULP.
            c2r_cfg = json.loads(json.dumps(config))
            orig_r = c2r_cfg["chain2"]["hard_body_radius_km_bits"]
            c2r_cfg["chain2"]["hard_body_radius_km_bits"] = bump_hex_1ulp(orig_r)
            c2r_cfg_path = tmp / "config_c2_radius_1ulp.json"
            c2r_cfg_path.write_text(json.dumps(c2r_cfg))
            c2r_out = tmp / "sid_c2_radius_1ulp.json"

            subprocess.run(
                [
                    str(rust_bin / "sidereon_close_approach"),
                    "--config",
                    str(c2r_cfg_path),
                    "--tle",
                    str(data_dir / "celestrak-stations-20200702.tle"),
                    "--out",
                    str(c2r_out),
                ],
                check=True,
            )
            pert_c2r = json.loads(c2r_out.read_text())
            c2r_s3 = compare.compare_chain2_step3_pc(base_c2["step3_pc"], pert_c2r["step3_pc"])
            self.assertGreater(c2r_s3["fields"]["pc"]["mismatches"], 0)
            self.assertEqual(c2r_s3["fields"]["pc"]["mismatches"], c2r_s3["nonzero_pc_reference"])

            # Chain 2b: move window_utc_jd.start[0] by exactly 1 ULP (moves Steps 2.1 and 2.2).
            c2t_cfg = json.loads(json.dumps(config))
            orig_jd0 = c2t_cfg["chain2"]["window_utc_jd"]["start"][0]
            c2t_cfg["chain2"]["window_utc_jd"]["start"][0] = bump_hex_1ulp(orig_jd0)
            c2t_cfg_path = tmp / "config_c2_jd_1ulp.json"
            c2t_cfg_path.write_text(json.dumps(c2t_cfg))
            c2t_out = tmp / "sid_c2_jd_1ulp.json"

            subprocess.run(
                [
                    str(rust_bin / "sidereon_close_approach"),
                    "--config",
                    str(c2t_cfg_path),
                    "--tle",
                    str(data_dir / "celestrak-stations-20200702.tle"),
                    "--out",
                    str(c2t_out),
                ],
                check=True,
            )
            pert_c2t = json.loads(c2t_out.read_text())
            c2t_s1 = compare.compare_chain2_step1_sgp4(base_c2["step1_sgp4"], pert_c2t["step1_sgp4"])
            c2t_s2 = compare.compare_chain2_step2_tca(base_c2["step2_tca"], pert_c2t["step2_tca"])
            self.assertEqual(c2t_s1["fields"]["position_x_km"]["mismatches"], c2t_s1["states_common"])
            self.assertEqual(c2t_s2["fields"]["tca_seconds"]["mismatches"], c2t_s2["encounters_common"])

            record = {
                "chain1": {
                    "perturbed_input": {
                        "field": "chain1.carrier_hz_bits",
                        "original_hex": orig_freq,
                        "perturbed_hex": c1_cfg["chain1"]["carrier_hz_bits"],
                        "ulp_shift": 1,
                    },
                    "detected_differences": {
                        "step5_iono_l1_m": c1_diff["fields"]["iono_l1_m"],
                    },
                },
                "chain2_radius": {
                    "perturbed_input": {
                        "field": "chain2.hard_body_radius_km_bits",
                        "original_hex": orig_r,
                        "perturbed_hex": c2r_cfg["chain2"]["hard_body_radius_km_bits"],
                        "ulp_shift": 1,
                    },
                    "detected_differences": {
                        "step3_pc": c2r_s3["fields"]["pc"],
                    },
                },
                "chain2_window_start": {
                    "perturbed_input": {
                        "field": "chain2.window_utc_jd.start[0]",
                        "original_hex": orig_jd0,
                        "perturbed_hex": c2t_cfg["chain2"]["window_utc_jd"]["start"][0],
                        "ulp_shift": 1,
                    },
                    "detected_differences": {
                        "step1_position_x_km": c2t_s1["fields"]["position_x_km"],
                        "step2_tca_seconds": c2t_s2["fields"]["tca_seconds"],
                    },
                },
            }
            (work_dir / "sensitivity-1ulp.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main()
