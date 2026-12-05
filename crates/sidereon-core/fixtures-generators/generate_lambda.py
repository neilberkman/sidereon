#!/usr/bin/env python3
"""RTKLIB LAMBDA ambiguities, decorrelated residuals and ratio.

The RTK arc regression lock receives RTKLIB's scores for each search it reports.
"""

import json
from pathlib import Path
import re
import struct
import subprocess
import sys


FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures"
LARGE = 2.0**52 + 1.0
# Ambiguities above 2^52 cycles, where RTKLIB rounds the decorrelated values.
LARGE_CASES = [
    ("large_ambiguity_diagonal", [LARGE, 0.25], [[1.0, 0.0], [0.0, 2.0]]),
    ("large_ambiguity_decorrelated", [LARGE, 0.375], [[5.0, 2.0], [2.0, 1.0]]),
    ("large_ambiguity_second_axis", [0.375, LARGE], [[1.0, 2.0], [2.0, 5.0]]),
]


def square(flat):
    n = int(len(flat) ** 0.5)
    return [flat[i * n:(i + 1) * n] for i in range(n)]


# Ambiguity searches of the RTK filter unit tests, as their diagnostics report them.
RTK_FILTER_CASES = [
    (
        "rtk_filter_update_epoch",
        [3.0000004747296676, -6.99999977384747, 12.00000033637571, -3.9999994405704737],
        square([
            6.483767072907269, 2.800994008415545, 6.081258810479028, 6.1848355241460276,
            2.800994008415545, 8.580754950017088, 5.667754078590737, 5.732745298903033,
            6.081258810479028, 5.667754078590737, 9.586318551511296, 4.581809915989515,
            6.1848355241460276, 5.732745298903033, 4.581809915989515, 9.516736834984753,
        ]),
    ),
    (
        "rtk_filter_fixed_batch",
        [4.000000003601279, -6.999999997241643, 8.99999998732209, -2.9999999938208153],
        square([
            6.483767202036242, 2.800994178241469, 6.08125894884034, 6.1848357228511235,
            2.800994178241469, 8.58075521932107, 5.66775427009115, 5.732745588223027,
            6.08125894884034, 5.66775427009115, 9.586318712366639, 4.58181012466987,
            6.1848357228511235, 5.732745588223027, 4.58181012466987, 9.51673716728557,
        ]),
    ),
]
ARC_FIXTURE = FIXTURES / "rtk_no_mask_c2a2aa6.json"
ARC_PREFIX = "rtk_no_mask_"
NUMBER = r"(-?[0-9][0-9.e+-]*)"
SEARCH = re.compile(
    r"integer_ratio: Some\(" + NUMBER + r"\), integer_best_score: Some\(" + NUMBER
    + r"\), integer_second_best_score: Some\(" + NUMBER + r"\), .*?float_cycles: \[(.*?)\], "
    r"covariance_cycles: \[(.*?)\]"
)


def arc_searches(document):
    """LAMBDA inputs and score locations of every search in the RTK arc lock."""
    for entry, record in document.items():
        if not isinstance(record, dict):
            continue
        for field, values in record.items():
            texts = values if isinstance(values, list) else [values]
            for index, text in enumerate(texts):
                if not isinstance(text, str):
                    continue
                matches = list(SEARCH.finditer(text))
                assert len(matches) <= 1, (entry, field, index)
                for search in matches:
                    a = [float(x) for x in re.findall(r'\("[^"]+", ' + NUMBER + r"\)", search[4])]
                    flat = [float(x) for x in search[5].split(", ")]
                    n = len(a)
                    assert len(flat) == n * n
                    q = [flat[i * n:(i + 1) * n] for i in range(n)]
                    name = f"{ARC_PREFIX}{entry}_{field}" + (f"_{index}" if isinstance(values, list) else "")
                    location = (entry, field, index if isinstance(values, list) else None)
                    yield name, a, q, location


def rust_debug(value):
    """Rust's `Debug` text for a finite binary64 value: the shortest decimal that reads back to it."""
    text = repr(value)
    mantissa, _, exponent = text.partition("e")
    if exponent:
        text = f"{mantissa}e{int(exponent)}"
    assert float(text) == value
    return text


def write_arc_scores(document, location, best, second, ratio):
    """Replace the reported scores of one arc search with RTKLIB's."""
    entry, field, index = location
    record = document[entry]
    text = record[field] if index is None else record[field][index]
    search = SEARCH.search(text)
    replacements = sorted(zip(search.regs[1:4], (ratio, best, second)), reverse=True)
    for (start, end), value in replacements:
        text = text[:start] + rust_debug(value) + text[end:]
    if index is None:
        record[field] = text
    else:
        record[field][index] = text
        if field == "epoch_search":
            record["epoch_integer_ratio_bits"][index] = int(bits(ratio), 16)


def bits(value):
    return struct.pack(">d", value).hex()


def from_bits(text):
    return struct.unpack(">d", bytes.fromhex(text))[0]


def main():
    fixture = FIXTURES / "lambda_golden.json"
    arc = json.loads(ARC_FIXTURE.read_text())
    generated = {name for name, *_ in LARGE_CASES + RTK_FILTER_CASES}
    cases = [
        case for case in json.loads(fixture.read_text())["cases"]
        if case["name"] not in generated and not case["name"].startswith(ARC_PREFIX)
    ]
    arc_locations = {}
    for name, a, q in LARGE_CASES + RTK_FILTER_CASES:
        cases.append({"name": name, "in_regime": False, "a": a, "Q": q})
    for name, a, q, location in arc_searches(arc):
        cases.append({"name": name, "in_regime": False, "a": a, "Q": q})
        assert name not in arc_locations, name
        arc_locations[name] = location
    assert len(arc_locations) == 6

    inputs = []
    for case in cases:
        values = (*case["a"], *(x for column in zip(*case["Q"], strict=True) for x in column))
        inputs.append(" ".join((str(len(case["a"])), *(float(x).hex() for x in values))))
    rows = subprocess.check_output([sys.argv[1]], input="\n".join(inputs), text=True)
    output = {
        "provenance": {
            "reference": "RTKLIB lambda",
            "revision": sys.argv[2],
            "fp_flags": ["-ffp-contract=off", "-fno-fast-math"],
            "libm": "0.2.16",
            "cases": "RTKLIB t_lambda utest1 and utest2; synthetic covariances; "
                     "ambiguities above 2^52 cycles; RTK filter searches; every "
                     "search reported in rtk_no_mask_c2a2aa6.json",
        },
        "cases": [],
    }
    for case, row in zip(cases, rows.splitlines(), strict=True):
        inputs = {key: case[key] for key in ("name", "in_regime", "a", "Q")}
        result = json.loads(row)
        if case["name"] in arc_locations:
            best, second = map(from_bits, result["lambda_residual_bits"])
            ratio = from_bits(result["lambda_ratio_bits"])
            write_arc_scores(arc, arc_locations[case["name"]], best, second, ratio)
        output["cases"].append(inputs | result)
    fixture.write_text(json.dumps(output, indent=2) + "\n")
    # The arc lock keeps the outputs of its source commit, with RTKLIB's
    # integer search scores in place of the scores that commit reported.
    arc["provenance"]["integer_score_reference"] = f"RTKLIB lambda {sys.argv[2]}"
    ARC_FIXTURE.write_text(json.dumps(arc, indent=2) + "\n")


if __name__ == "__main__":
    main()
