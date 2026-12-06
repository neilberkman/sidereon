"""Skyfield reference configuration.

`configure` evaluates Skyfield's NumPy elementary functions with the C
library, which the portable libm preload replaces. Matrix products remain
NumPy `einsum` calls, and the nutation series remains NumPy `dot` calls
through the loaded FlexiBLAS backend.
"""

import ctypes
from importlib import import_module
from pathlib import Path
import re

import numpy as np


def timescale():
    from skyfield.api import load
    from skyfield.data.iers import build_timescale_arrays
    from skyfield.timelib import Timescale

    table = Path(__file__).resolve().parents[0].parent / "src" / "astro" / "data" / "iers.rs"
    rows = re.findall(r"mjd: (\d+),\s*ut1_utc: ([-.\d]+),", table.read_text())
    mjd, dut1 = np.array(rows, dtype=np.float64).T
    tt, delta_t, _, _ = build_timescale_arrays(mjd, dut1)
    builtin = load.timescale(builtin=True)
    return Timescale((tt, delta_t), builtin.leap_dates, builtin.leap_offsets)


def blas_provenance(*extensions):
    backends = []
    for extension in (np._core._multiarray_umath, *extensions):
        library = ctypes.CDLL(extension.__file__)
        current_backend = library.flexiblas_current_backend
        current_backend.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        current_backend.restype = ctypes.c_int
        name = ctypes.create_string_buffer(128)
        if current_backend(name, len(name)) <= 0 or name.value != b"NETLIB":
            raise RuntimeError(f"{extension.__name__} requires FlexiBLAS NETLIB, got {name.value!r}")
        backends.append("FlexiBLAS " + name.value.decode("ascii"))
    return backends


def configure():
    if np.__version__ != "2.5.5":
        raise RuntimeError(f"requires NumPy 2.5.5, got {np.__version__}")
    process = ctypes.CDLL(None)
    functions = {}
    for symbol, alias, arity in [
        ("sin", "sin", 1),
        ("cos", "cos", 1),
        ("tan", "tan", 1),
        ("atan2", "arctan2", 2),
        ("hypot", "hypot", 2),
        ("asin", "arcsin", 1),
        ("acos", "arccos", 1),
    ]:
        function = getattr(process, symbol)
        function.argtypes = [ctypes.c_double] * arity
        function.restype = ctypes.c_double
        functions[alias] = np.vectorize(function, otypes=[np.float64])

    for module_name in (
        "earthlib", "framelib", "functions", "nutationlib", "positionlib",
        "precessionlib", "sgp4lib", "timelib", "toposlib",
    ):
        module = import_module("skyfield." + module_name)
        for name, function in functions.items():
            if hasattr(module, name):
                setattr(module, name, function)
