"""Provenance checks of the pinned builds the rows use as bit-exact references.

Each check raises unless the running process uses the pinned build:

* `pinned_sgp4`: python-sgp4 2.22's C++ extension as `pinned_sgp4` in env.sh
  builds it, imported from `$PINNED_SGP4_SITE`;
* `portable_math`: the portable libm preloaded, with its interception counts
  (`portable_math_provenance` of the fixture generators).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CORE_GENERATORS = ROOT / "crates/sidereon-core/fixtures-generators"
SGP4_VERSION = "2.22"


def pinned_sgp4() -> dict:
    import sgp4
    from sgp4.api import accelerated

    site = Path(os.environ["PINNED_SGP4_SITE"]).resolve()
    if sgp4.__version__ != SGP4_VERSION or not accelerated:
        raise RuntimeError(f"sgp4 is {sgp4.__version__} (accelerated: {accelerated}), "
                           f"not the {SGP4_VERSION} C++ build")
    from sgp4 import vallado_cpp

    extension = Path(vallado_cpp.__file__).resolve()
    if site not in extension.parents:
        raise RuntimeError(f"sgp4's extension {extension} is not the build in {site}")
    flags = site / "sgp4-flags.txt"
    if not flags.is_file():
        raise RuntimeError(f"{site} has no build record")
    return {"sgp4_version": sgp4.__version__, "sgp4_extension": str(extension),
            "sgp4_build": flags.read_text().strip().splitlines()}


def portable_math() -> dict:
    if str(CORE_GENERATORS) not in sys.path:
        sys.path.insert(0, str(CORE_GENERATORS))
    from statistics_arithmetic import portable_math_provenance

    return portable_math_provenance()
