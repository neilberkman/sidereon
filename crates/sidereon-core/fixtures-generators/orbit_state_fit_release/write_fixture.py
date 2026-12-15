"""Write the release probe's results into a state-only orbit fit lock.

usage: write_fixture.py <fixture.json> <probe.log> <rustc version>

Replaces each case's "expected" block with the probe result of the same
label and records the compiler version in "_source". Case inputs are kept.
"""

import json
import sys

MARKER = "ORBIT_STATE_FIT_RELEASE "


def dump(value, indent=0, inline_items=False):
    """JSON with scalar lists, and the members of "samples", on one line."""
    if not isinstance(value, (list, dict)) or (
        isinstance(value, list)
        and all(not isinstance(item, (list, dict)) for item in value)
    ):
        return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
    pad = "  " * (indent + 1)
    end = "  " * indent
    if isinstance(value, dict):
        items = [
            f"{pad}{json.dumps(key, ensure_ascii=False)}: "
            f"{dump(item, indent + 1, key == 'samples')}"
            for key, item in value.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + end + "}"
    items = [
        pad
        + (
            json.dumps(item, ensure_ascii=False, separators=(", ", ": "))
            if inline_items
            else dump(item, indent + 1)
        )
        for item in value
    ]
    return "[\n" + ",\n".join(items) + "\n" + end + "]"


def main():
    fixture_path, log_path, rustc = sys.argv[1:]
    with open(fixture_path, encoding="utf-8") as handle:
        fixture = json.load(handle)
    lines = [
        line[len(MARKER):]
        for line in open(log_path, encoding="utf-8")
        if line.startswith(MARKER)
    ]
    if len(lines) != 1:
        sys.exit(f"expected one probe result line, found {len(lines)}")
    results = json.loads(lines[0])
    cases = fixture["cases"]
    if [case["label"] for case in cases] != [result["label"] for result in results]:
        sys.exit("probe labels do not match the fixture cases")
    for case, result in zip(cases, results):
        del result["label"]
        case["expected"] = result
    fixture["_source"]["rustc"] = rustc.strip()
    with open(fixture_path, "w", encoding="utf-8") as handle:
        handle.write(dump(fixture) + "\n")


if __name__ == "__main__":
    main()
