"""Label the Orekit measurement interval in TDB seconds past J2000."""

import json
import platform
import struct
import sys

import numpy
import skyfield
from numpy._core import _multiarray_umath
from skyfield.constants import DAY_S, T0
from skyfield.timelib import tdb_minus_tt
from statistics_arithmetic import portable_math_provenance


def tdb_seconds(tt_bits):
    # Orekit supplies elapsed TT in seconds. Keep that unit for the ledger
    # and ask Skyfield for the offset at the corresponding two-part date.
    tt, = struct.unpack(">d", bytes.fromhex(tt_bits))
    return tt + tdb_minus_tt(T0, tt / DAY_S)


if skyfield.__version__ != "1.54" or numpy.__version__ != "2.5.5":
    raise RuntimeError("Skyfield 1.54 and NumPy 2.5.5 required")

config = numpy.__config__.CONFIG
if (config["Build Dependencies"]["blas"]["name"] != "flexiblas"
        or "-ffp-contract=off" not in config["Compilers"]["c"]["args"].split()
        or _multiarray_umath.__cpu_baseline__ or _multiarray_umath.__cpu_dispatch__):
    raise RuntimeError("NumPy requires FlexiBLAS and scalar kernels with FP contraction disabled")

fixture = json.load(sys.stdin)
fixture["_source"].update(
    time_reference="skyfield.timelib.tdb_minus_tt",
    skyfield=skyfield.__version__,
    numpy=numpy.__version__,
    numpy_flags="-ffp-contract=off",
    flexiblas="netlib",
    python=platform.python_version(),
)
ledger = fixture["state_only"]["ledger"]
before = portable_math_provenance()["portable_math_shim"]["intercepted_functions"]
start = tdb_seconds(ledger["start_tt_s"])
end = tdb_seconds(ledger["end_tt_s"])
shim = portable_math_provenance()["portable_math_shim"]
calls = shim.pop("intercepted_functions").get("sin", 0) - before.get("sin", 0)
if calls != 14:
    raise RuntimeError("Expected seven portable sine calls per Skyfield epoch")
fixture["_source"]["portable_math_shim"] = dict(
    shim, flags="--release --locked --offline --features preload",
    LD_PRELOAD="libgeometry_oracle_math.so", sin_calls=calls,
)
ledger["start_tdb_s"] = struct.pack(">d", start).hex()
ledger["end_tdb_s"] = struct.pack(">d", end).hex()
ledger["duration_s"] = struct.pack(">d", end - start).hex()
print(json.dumps(fixture, indent=2))
