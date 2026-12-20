"""Download the public inputs named in config.json into a data directory.

Every product is fetched once over HTTPS, decompressed when it is gzip, and
checked against the SHA-256 recorded in config.json. Both pipelines then read
the same decompressed files.

Usage: python fetch_data.py DATA_DIR
"""

import gzip
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def download(url: str, attempts: int = 4) -> bytes:
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def main() -> int:
    data_dir = Path(sys.argv[1])
    data_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((HERE / "config.json").read_text())
    failures = 0
    for product in config["products"]:
        target = data_dir / product["file"]
        if not target.exists():
            payload = download(product["url"])
            if product["url"].endswith(".gz"):
                payload = gzip.decompress(payload)
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(payload)
            tmp.replace(target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        expected = product.get("sha256")
        status = "ok" if expected == digest else ("unpinned" if expected is None else "MISMATCH")
        if status == "MISMATCH":
            failures += 1
        print(f"{status:9s} {digest} {product['file']}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
