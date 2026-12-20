#!/usr/bin/env python3
"""Measure the rtklib-rinex-read row, check agreement and write results.json."""

import argparse
import json
import struct
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
import bench  # noqa: E402

FIXTURE_1H = "crates/sidereon-core/tests/fixtures/obs/WTZR00DEU_R_20201770000_01D_30S_MO_120epoch.rnx"
# warm-up calls, minimum samples, maximum samples, minimum measured milliseconds
PLANS = {
    "obs_24h": [2, 15, 400, 10000],
    "obs_1h": [5, 50, 20000, 5000],
    "nav_24h": [5, 50, 20000, 5000],
    "nav_store_24h": [5, 50, 20000, 5000],
}
COLD_REPETITIONS = {"obs_24h": 10, "obs_1h": 20, "nav_24h": 20, "nav_store_24h": 20}
EXAMPLES = 5


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("all", "agreement", "measure"),
        default="all",
    )
    for name in ("rtklib-reference", "rtklib-stock", "sidereon", "build", "inputs", "obs",
                 "nav", "work", "root", "output", "sidereon-commit"):
        parser.add_argument(f"--{name}", required=True)
    return parser.parse_args(argv)


def float32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def double(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def compare_obs(rtklib_dump, sidereon_dump):
    """Every observable Sidereon parsed against the slot RTKLIB stored it in."""
    stored = {}
    slot_codes = defaultdict(lambda: defaultdict(set))
    with open(rtklib_dump, encoding="ascii") as handle:
        for line in handle:
            label, sat, slot, code, p, l, d, s, lli = line.split()
            stored[(label, sat, int(slot))] = (
                int(p, 16),
                int(l, 16),
                int(d, 16),
                int(s, 16),
                int(lli),
            )
            if code != "-":
                slot_codes[sat[0]][int(slot)].add(code)
    signal_slot = {}
    ambiguous = []
    for system, slots in slot_codes.items():
        for slot, codes in slots.items():
            if len(codes) != 1:
                ambiguous.append(f"{system} slot {slot}: {sorted(codes)}")
                continue
            signal_slot[(system, next(iter(codes)))] = slot

    kinds = {"C": "pseudorange", "L": "carrier_phase", "D": "doppler", "S": "signal_strength"}
    result = {
        name: {"compared": 0, "bit_equal": 0, "max_abs_diff": 0.0, "examples": []}
        for name in kinds.values()
    }
    result["loss_of_lock"] = {"compared": 0, "equal": 0, "examples": []}
    not_retained = Counter()
    zero_values = Counter()
    used = set()
    values = 0
    with open(sidereon_dump, encoding="ascii") as handle:
        for line in handle:
            label, sat, code, value, lli, _ssi = line.split()
            if value == "-":
                continue
            values += 1
            kind = kinds.get(code[0])
            slot = signal_slot.get((sat[0], code[1:]))
            if kind is None or slot is None:
                not_retained[f"{sat[0]} {code}"] += 1
                continue
            bits = int(value, 16)
            if double(bits) == 0.0 and lli in ("-", "0"):
                zero_values[f"{sat[0]} {code}"] += 1
                continue
            record = stored.get((label, sat, slot))
            index = "CLDS".index(code[0])
            used.add((label, sat, slot, index))
            entry = result[kind]
            entry["compared"] += 1
            if record is None:
                got = None
            elif index >= 2:
                got = record[index]
                bits = float32_bits(double(bits))
            else:
                got = record[index]
            if got == bits:
                entry["bit_equal"] += 1
            else:
                if got is not None:
                    a = double(got) if index < 2 else struct.unpack("<f", struct.pack("<I", got))[0]
                    b = double(int(value, 16))
                    entry["max_abs_diff"] = max(entry["max_abs_diff"], abs(a - b))
                if len(entry["examples"]) < EXAMPLES:
                    entry["examples"].append(f"{label} {sat} {code} sidereon={value} rtklib={got}")
            if code[0] == "L":
                flag = (0 if lli == "-" else int(lli)) & 3
                lock = result["loss_of_lock"]
                lock["compared"] += 1
                if record is not None and record[4] == flag:
                    lock["equal"] += 1
                elif len(lock["examples"]) < EXAMPLES:
                    lock["examples"].append(f"{label} {sat} {code} sidereon={flag} "
                                            f"rtklib={record[4] if record else None}")
    rtklib_only = 0
    for (label, sat, slot), record in stored.items():
        for index in range(4):
            if record[index] != 0 and (label, sat, slot, index) not in used:
                rtklib_only += 1
    compared = sum(result[k]["compared"] for k in kinds.values())
    equal = sum(result[k]["bit_equal"] for k in kinds.values())
    return {
        "sidereon_values": values,
        "values_compared": compared,
        "values_bit_equal": equal,
        "per_kind": result,
        "values_rtklib_does_not_keep": dict(sorted(not_retained.items())),
        "zero_values_rtklib_does_not_store": dict(sorted(zero_values.items())),
        "rtklib_values_without_sidereon_value": rtklib_only,
        "rtklib_slots_with_more_than_one_code": ambiguous,
        "bit_exact_on_compared_values": compared > 0
        and compared == equal
        and result["loss_of_lock"]["compared"] == result["loss_of_lock"]["equal"]
        and rtklib_only == 0
        and not ambiguous,
    }


def counts(path):
    with open(path, encoding="ascii") as handle:
        return {line.split()[0]: int(line.split()[1]) for line in handle
                if int(line.split()[1])}


def main(argv=None):
    args = arguments(argv)
    if args.mode == "measure":
        bench.require_existing_results(args.output, "rtklib-rinex-read")
    root = Path(args.root)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    files = {"obs_24h": Path(args.obs), "obs_1h": root / FIXTURE_1H,
             "nav_24h": Path(args.nav), "nav_store_24h": Path(args.nav)}
    modes = {"obs_24h": "obs", "obs_1h": "obs", "nav_24h": "nav", "nav_store_24h": "nav-store"}
    implementations = {
        "rtklib-demo5-stock": args.rtklib_stock,
        "rtklib-demo5-reference-arithmetic": args.rtklib_reference,
        "sidereon": args.sidereon,
    }

    timings = []
    if args.mode in ("all", "measure"):
        for measurement, path in files.items():
            for name, binary in implementations.items():
                for record in bench.warm(name, [binary, "warm", modes[measurement], path,
                                                *PLANS[measurement]]):
                    record["measurement"] = measurement
                    timings.append(record)
            for name, binary in implementations.items():
                timings.append(bench.cold(name, f"{measurement}_cold",
                                          [binary, "cold", modes[measurement], path],
                                          COLD_REPETITIONS[measurement]))

    agreement = {}
    nav_counts = {}
    if args.mode in ("all", "agreement"):
        for label, path in (("obs_24h", files["obs_24h"]), ("obs_1h", files["obs_1h"])):
            sidereon_dump = work / f"{label}-sidereon.txt"
            bench.run_dump([args.sidereon, "dump", "obs", path, sidereon_dump])
            agreement[label] = {}
            for name in ("rtklib-demo5-stock", "rtklib-demo5-reference-arithmetic"):
                dump = work / f"{label}-{name}.txt"
                bench.run_dump([implementations[name], "dump", "obs", path, dump])
                agreement[label][f"sidereon_vs_{name}"] = compare_obs(dump, sidereon_dump)
        for name, binary in implementations.items():
            dump = work / f"nav-{name}.txt"
            bench.run_dump([binary, "dump", "nav", files["nav_24h"], dump])
            nav_counts[name] = counts(dump)
        agreement["nav_24h_record_counts"] = nav_counts

    version = next(
        line.split('"')[1]
        for line in (root / "crates/sidereon-core/Cargo.toml").read_text().splitlines()
        if line.startswith("version")
    )
    reference_meta = {
        "library": "RTKLIB demo5 (rtklibexplorer/RTKLIB)",
        "function": "readrnx (and uniqnav for nav_store)",
        **json.loads(Path(args.build).read_text()),
    }
    sidereon_meta = {
        "crate": "sidereon-core",
        "version": version,
        "commit": args.sidereon_commit,
        "build": "cargo +1.98.1 build --release (default features, default release "
        "profile, dependency versions from the repository Cargo.lock)",
        "functions": {
            "obs": "rinex::observations::RinexObs::parse",
            "nav": "rinex::nav::parse_nav_file",
            "nav_store": "ephemeris::BroadcastEphemeris::from_nav",
        },
    }
    measurements_meta = {
        "obs_24h": "read and parse the full-day observation file (2880 epochs)",
        "obs_1h": "read and parse the first 120 epochs of the same day",
        "nav_24h": "read and parse the day's navigation file: RTKLIB readrnx, "
        "Sidereon parse_nav_file",
        "nav_store_24h": "the same, ready for ephemeris evaluation: RTKLIB readrnx + "
        "uniqnav, Sidereon BroadcastEphemeris::from_nav",
        "per_call": "each call reads the file from the page cache, parses it and frees "
        "the result (RTKLIB freeobs/freenav, Rust drop)",
        "cold": "wall time of a new process making one call",
        "measure_command": "benchmarks/reference-comparison/rtklib-rinex-read/run.sh --measure",
        "plans": PLANS,
        "cold_repetitions": COLD_REPETITIONS,
        "plan_fields": ["warmup_calls", "min_samples", "max_samples", "min_total_ms"],
    }
    generated_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    host_info = bench.host()

    if args.mode == "measure":
        bench.update_results_with_timings(
            args.output,
            "rtklib-rinex-read",
            timings,
            {
                "reference": reference_meta,
                "sidereon": sidereon_meta,
                "measurements": measurements_meta,
                "host": host_info,
                "generated_utc": generated_utc,
            },
        )
        for record in timings:
            s = record["summary"]
            print(f"{record['implementation']:36s} {record['measurement']:20s} "
                  f"median={s['median'] / 1e6:10.3f} ms iqr={s['iqr'] / 1e6:9.3f} ms n={s['n']}")
        return

    obs_ok = all(
        agreement[label]["sidereon_vs_rtklib-demo5-reference-arithmetic"][
            "bit_exact_on_compared_values"
        ]
        for label in ("obs_24h", "obs_1h")
    )
    nav_ok = (
        nav_counts["sidereon"] == nav_counts["rtklib-demo5-reference-arithmetic"]
        and bool(nav_counts["sidereon"])
        and "undecoded" not in nav_counts["sidereon"]
        and "other" not in nav_counts["sidereon"]
    )
    inputs = json.loads(Path(args.inputs).read_text())
    inputs["observation_1h"] = {"path": FIXTURE_1H, "sha256": bench.sha256(files["obs_1h"]),
                                "note": "repository fixture: the first 120 epochs of the day"}
    document = {
        "row": "rtklib-rinex-read",
        "description": "RINEX 3 observation and navigation file reading: RTKLIB demo5 "
        "readrnx against Sidereon's RINEX parsers",
        "reference": reference_meta,
        "sidereon": sidereon_meta,
        "inputs": inputs,
        "measurements": measurements_meta,
        "agreement": {
            "method": "every observable value Sidereon parses is compared with the value "
            "RTKLIB stores for the same epoch, satellite and signal: pseudorange and "
            "carrier phase as binary64 bits, Doppler and signal strength as the binary32 "
            "bits RTKLIB stores (Sidereon's value converted to binary32), and the carrier "
            "loss-of-lock indicator's two low bits. A signal's RTKLIB slot is read from "
            "the code RTKLIB records with each stored pseudorange. Navigation agreement "
            "compares per-system decoded ephemeris counts and rejects any undecoded or "
            "non-ephemeris entry.",
            "nav_24h_counts_match": nav_ok,
            "status": "pass" if (obs_ok and nav_ok) else "fail",
            "results": agreement,
        },
        "timings": timings,
        "host": host_info,
        "generated_utc": generated_utc,
    }
    bench.write_results(args.output, document)
    for label in ("obs_24h", "obs_1h"):
        for name, result in agreement[label].items():
            print(f"{label} {name}: compared={result['values_compared']} "
                  f"bit_equal={result['values_bit_equal']} "
                  f"not_kept={sum(result['values_rtklib_does_not_keep'].values())} "
                  f"rtklib_only={result['rtklib_values_without_sidereon_value']} "
                  f"bit_exact={result['bit_exact_on_compared_values']}")
    print("nav counts", json.dumps(nav_counts))
    for record in timings:
        s = record["summary"]
        print(f"{record['implementation']:36s} {record['measurement']:20s} "
              f"median={s['median'] / 1e6:10.3f} ms iqr={s['iqr'] / 1e6:9.3f} ms n={s['n']}")
    print(f"agreement status: {document['agreement']['status']}")
    if document["agreement"]["status"] != "pass":
        sys.exit(1)


if __name__ == "__main__":
    main()
