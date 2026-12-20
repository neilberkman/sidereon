"""Reference Chain 2 Step 3 wrapper: streams Step 2 hex states into RefStep3OrekitPc."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hexfloat import EnvironmentMismatch, verify_orekit_classpath


def run_step3(
    step2_path: Path,
    config_path: Path,
    classes_dir: Path,
    out_path: Path,
    mode: str,
    java_bin: str | None = None,
    orekit_cp: str | None = None,
) -> None:
    config = json.loads(config_path.read_text())
    c2 = config["chain2"]
    step2 = json.loads(step2_path.read_text())

    header = " ".join(
        [
            *[word for row in c2["covariance_a_km2_bits"] for word in row],
            *[word for row in c2["covariance_b_km2_bits"] for word in row],
            c2["hard_body_radius_km_bits"],
        ]
    )
    lines = [header + "\n"]
    for enc in step2["encounters"]:
        lines.append(
            " ".join(
                enc["pos_a_km_bits"]
                + enc["vel_a_km_s_bits"]
                + enc["pos_b_km_bits"]
                + enc["vel_b_km_s_bits"]
            )
            + "\n"
        )

    if not java_bin:
        java_home = os.environ.get("JAVA_HOME")
        java_bin = str(Path(java_home) / "bin" / "java") if java_home else "java"
    orekit_cp = orekit_cp or os.environ.get("OREKIT_CP", "")
    if not orekit_cp:
        raise SystemExit("OREKIT_CP or --orekit-cp must point to Orekit and Hipparchus jars")
    verified_jars = None
    if mode == "pinned":
        try:
            verified_jars = verify_orekit_classpath(orekit_cp)
        except EnvironmentMismatch as err:
            raise SystemExit(f"ref_chain2_step3_orekit.py: {err}") from None
    classpath = f"{classes_dir}:{orekit_cp}"
    cmd = [java_bin, "-XX:ActiveProcessorCount=1"]
    if mode == "pinned":
        cmd.append("-Xbatch")
    cmd += ["-cp", classpath, "RefStep3OrekitPc", mode]

    proc = subprocess.run(cmd, input="".join(lines), text=True, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"RefStep3OrekitPc exited {proc.returncode}: {proc.stderr.strip()}")

    out_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not out_lines or not out_lines[0].startswith("# "):
        raise SystemExit(f"missing metadata header from RefStep3OrekitPc: {proc.stdout[:200]!r}")
    meta = dict(part.split("=", 1) for part in out_lines[0][2:].split())
    meta["mode"] = mode
    if verified_jars is not None:
        meta["verified_jars_sha256"] = verified_jars
    data_lines = out_lines[1:]
    if len(data_lines) != len(step2["encounters"]):
        raise SystemExit(
            f"expected {len(step2['encounters'])} Orekit rows, got {len(data_lines)}"
        )

    rows = []
    for enc, line in zip(step2["encounters"], data_lines):
        miss_km, rel_speed, sx_km, sz_km, pc = line.split()
        rows.append(
            {
                "pair": enc["pair"],
                "event_index": enc["event_index"],
                "miss_km_bits": miss_km,
                "relative_speed_km_s_bits": rel_speed,
                "sigma_x_km_bits": sx_km,
                "sigma_z_km_bits": sz_km,
                "pc_bits": pc,
            }
        )

    payload = {
        "step": "chain2_step3_pc",
        "environment": meta,
        "count": len(rows),
        "encounters": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--step2", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("pinned", "ordinary"), required=True)
    parser.add_argument("--java")
    parser.add_argument("--orekit-cp")
    args = parser.parse_args()
    run_step3(args.step2, args.config, args.classes, args.out, args.mode, args.java, args.orekit_cp)


if __name__ == "__main__":
    main()
