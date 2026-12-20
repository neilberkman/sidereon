"""Reference Chain 1 Step 5 wrapper: streams Step 2 + Step 4 hex outputs into ref_step5_rtklib_media."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hexfloat import EnvironmentMismatch, f64_to_hex, sha256_file, verify_pinned_rtklib_binary

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]


def run_step5(
    step2_path: Path,
    step4_path: Path,
    ionex_path: Path,
    config_path: Path,
    media_bin: Path,
    out_path: Path,
    mode: str,
    use_gtime_us: bool,
) -> None:
    env_meta: dict = {
        "mode": mode,
        "reference": "RTKLIB demo5 75a2e56275485b21a67bd35bc94bbeb8936e1a74",
        "binary": media_bin.name,
        "time_input": "gtime_us" if use_gtime_us else "epoch2time_utc",
    }
    if mode == "pinned":
        try:
            env_meta.update(verify_pinned_rtklib_binary(media_bin, REPO_ROOT))
        except EnvironmentMismatch as err:
            raise SystemExit(f"ref_step5_media.py: {err}") from None
    else:
        if not media_bin.is_file():
            raise SystemExit(f"missing RTKLIB binary: {media_bin}")
        env_meta["binary_sha256"] = sha256_file(media_bin)

    config = json.loads(config_path.read_text())
    c1 = config["chain1"]
    step2 = json.loads(step2_path.read_text())
    step4 = json.loads(step4_path.read_text())

    station_idx = int(c1["station_epoch_index"])
    station = next(row for row in step2["epochs"] if row["epoch_index"] == station_idx)

    stdin_lines = []
    for ev in step4["events"]:
        if use_gtime_us:
            us = int(ev["unix_us"])
            whole_s, rem_us = divmod(us, 1_000_000)
            # Matches Sidereon Instant::from_nanos -> RtklibEpoch::from_instant ((rem_us * 1000) / 1e9)
            frac_hex = f64_to_hex((rem_us * 1000) / 1.0e9)
            stdin_lines.append(
                f"gtime {whole_s} {frac_hex} {ev['azimuth_deg_bits']} {ev['elevation_deg_bits']}\n"
            )
        else:
            y, mo, da, hr, mn = ev["utc_civil"]
            stdin_lines.append(
                f"epoch {y} {mo} {da} {hr} {mn} {ev['utc_sec_bits']} "
                f"{ev['azimuth_deg_bits']} {ev['elevation_deg_bits']}\n"
            )

    proc = subprocess.run(
        [
            str(media_bin),
            str(ionex_path),
            station["lat_deg_bits"],
            station["lon_deg_bits"],
            station["alt_m_bits"],
            c1["relative_humidity_bits"],
            c1["carrier_hz_bits"],
        ],
        input="".join(stdin_lines),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"ref_step5_rtklib_media exited {proc.returncode}: {proc.stderr.strip()}")

    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != len(step4["events"]):
        raise SystemExit(f"expected {len(step4['events'])} media rows, got {len(lines)}")

    rows = []
    for ev, line in zip(step4["events"], lines):
        zhd, ztd, mh, mw, slant_dry, slant_total, iono = line.split()
        rows.append(
            {
                "norad": ev["norad"],
                "pass_index": ev["pass_index"],
                "kind": ev["kind"],
                "unix_us": ev["unix_us"],
                "tropo_zhd_m_bits": zhd,
                "tropo_ztd_m_bits": ztd,
                "tropo_map_dry_bits": mh,
                "tropo_map_wet_bits": mw,
                "tropo_slant_dry_m_bits": slant_dry,
                "tropo_slant_total_m_bits": slant_total,
                "iono_l1_m_bits": iono,
            }
        )

    payload = {
        "step": "chain1_step5_media",
        "environment": env_meta,
        "count": len(rows),
        "events": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--step2", type=Path, required=True)
    parser.add_argument("--step4", type=Path, required=True)
    parser.add_argument("--ionex", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--media-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("pinned", "ordinary"), required=True)
    parser.add_argument("--use-gtime-us", action="store_true")
    args = parser.parse_args()
    run_step5(
        args.step2,
        args.step4,
        args.ionex,
        args.config,
        args.media_bin,
        args.out,
        args.mode,
        args.use_gtime_us,
    )


if __name__ == "__main__":
    main()
