"""Reference Chain 1 Step 1 wrapper: verifies pinned RTKLIB binary and runs ref_step1_rtklib_spp."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hexfloat import EnvironmentMismatch, sha256_file, verify_pinned_rtklib_binary

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]


def run_step1(
    obs_path: Path,
    nav_path: Path,
    config_path: Path,
    spp_bin: Path,
    out_path: Path,
    mode: str,
) -> None:
    env_meta: dict = {
        "mode": mode,
        "reference": "RTKLIB demo5 75a2e56275485b21a67bd35bc94bbeb8936e1a74",
        "binary": spp_bin.name,
    }
    if mode == "pinned":
        try:
            env_meta.update(verify_pinned_rtklib_binary(spp_bin, REPO_ROOT))
        except EnvironmentMismatch as err:
            raise SystemExit(f"ref_step1_spp.py: {err}") from None
    else:
        if not spp_bin.is_file():
            raise SystemExit(f"missing RTKLIB binary: {spp_bin}")
        env_meta["binary_sha256"] = sha256_file(spp_bin)

    config = json.loads(config_path.read_text())
    c1 = config["chain1"]
    proc = subprocess.run(
        [
            str(spp_bin),
            str(obs_path),
            str(nav_path),
            c1["spp_mode"],
            c1["spp_elevation_mask_deg_bits"],
            str(out_path),
        ],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"ref_step1_rtklib_spp exited {proc.returncode}: {proc.stderr.strip()}")

    payload = json.loads(out_path.read_text())
    payload["environment"] = env_meta
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--obs", type=Path, required=True)
    parser.add_argument("--nav", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--spp-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("pinned", "ordinary"), required=True)
    args = parser.parse_args()
    run_step1(args.obs, args.nav, args.config, args.spp_bin, args.out, args.mode)


if __name__ == "__main__":
    main()
