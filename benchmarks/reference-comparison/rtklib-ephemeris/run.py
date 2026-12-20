#!/usr/bin/env python3
"""Measure the rtklib-ephemeris row, check agreement and write results.json."""

import argparse
import json
import re
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
import bench  # noqa: E402

SP3 = "crates/sidereon-core/tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
# warm-up calls, minimum samples, maximum samples, minimum measured milliseconds
PLANS = {"epoch": [288, 2880, 200000, 3000], "day": [1, 7, 200, 20000]}
COLD_REPETITIONS = 10
FIELDS = ["x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s", "clock_s", "clock_rate_s_s"]
# satposs returns the broadcast clock drift, which the Sidereon placement does not.
COMPARED = {"broadcast": FIELDS[:7], "sp3": FIELDS}
EXAMPLES = 5


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("all", "agreement", "measure"),
        default="all",
    )
    for name in ("rtklib-reference", "rtklib-stock", "sidereon", "build", "inputs", "nav",
                 "work", "root", "output", "sidereon-commit"):
        parser.add_argument(f"--{name}", required=True)
    return parser.parse_args(argv)


def satellites_in_nav(path):
    """Satellite tokens that open a record after the header of a RINEX 3 NAV file."""
    tokens, body = set(), False
    record = re.compile(r"^([GRECJSI][0-9]{2}) [0-9]{4} ")
    with open(path, encoding="ascii", errors="replace") as handle:
        for line in handle:
            if body:
                match = record.match(line)
                if match:
                    tokens.add(match.group(1))
            elif "END OF HEADER" in line:
                body = True
    return sorted(tokens)


def satellites_in_sp3(path):
    with open(path, encoding="ascii") as handle:
        return sorted({line[1:4] for line in handle if line.startswith("P")})


def double(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def read_dump(path):
    rows = {}
    with open(path, encoding="ascii") as handle:
        for line in handle:
            parts = line.split()
            rows[(parts[0], parts[1])] = (
                int(parts[2]),
                [None if value == "-" else int(value, 16) for value in parts[3:]],
            )
    return rows


def new_system(fields):
    return {
        "placed_by_both": 0,
        "placed_by_neither": 0,
        "placed_by_reference_only": 0,
        "placed_by_candidate_only": 0,
        "reference_state_rejected_by_rtklib_satexclude_and_not_placed_by_candidate": 0,
        "reference_sentinel_clock_rate_not_given_by_candidate": 0,
        "bit_equal_states": 0,
        "bit_equal": {f: 0 for f in fields},
        "bit_different": {f: 0 for f in fields},
        "max_abs_diff": {f: 0.0 for f in fields},
        "value_only_in_reference": {f: 0 for f in fields},
        "value_only_in_candidate": {f: 0 for f in fields},
    }


def compare(product, reference_path, candidate_path):
    """Placement and field bits of two dumps keyed by epoch and satellite.

    Reference status 2 is a broadcast state RTKLIB places but its own satexclude
    rejects; a candidate that places nothing there agrees with RTKLIB's usable set.
    Reference status 3 is an SP3 state whose clock is present at t but absent at
    t + 1 ms, where RTKLIB peph2pos forms dts[1] against its missing-clock sentinel;
    an absent candidate clock rate (`-`) is accepted only there. A `-` field on
    both sides agrees that no SP3 clock exists at t; any other omitted or extra
    value fails agreement.
    """
    reference, candidate = read_dump(reference_path), read_dump(candidate_path)
    fields = COMPARED[product]
    systems = defaultdict(lambda: new_system(fields))
    examples = []
    for key in sorted(set(reference) | set(candidate)):
        system = systems[key[1][0]]
        rstat, rbits = reference.get(key, (0, []))
        cstat, cbits = candidate.get(key, (0, []))
        if not rstat and not cstat:
            system["placed_by_neither"] += 1
            continue
        if rstat and not cstat:
            if product == "broadcast" and rstat == 2:
                system["reference_state_rejected_by_rtklib_satexclude_and_not_placed_by_candidate"] += 1
            else:
                system["placed_by_reference_only"] += 1
                if len(examples) < EXAMPLES:
                    examples.append(f"{key[0]} {key[1]} placed by the reference only")
            continue
        if cstat and not rstat:
            system["placed_by_candidate_only"] += 1
            if len(examples) < EXAMPLES:
                examples.append(f"{key[0]} {key[1]} placed by the candidate only")
            continue
        system["placed_by_both"] += 1
        equal = True
        unexpected_diff = False
        for index, field in enumerate(fields):
            r, c = rbits[index], cbits[index]
            if r is None and c is None:
                system["bit_equal"][field] += 1
            elif r is None:
                system["value_only_in_candidate"][field] += 1
                equal = False
                unexpected_diff = True
            elif c is None:
                if product == "sp3" and field == "clock_rate_s_s" and rstat == 3:
                    system["reference_sentinel_clock_rate_not_given_by_candidate"] += 1
                    equal = False
                else:
                    system["value_only_in_reference"][field] += 1
                    equal = False
                    unexpected_diff = True
            elif r == c:
                system["bit_equal"][field] += 1
            else:
                system["bit_different"][field] += 1
                system["max_abs_diff"][field] = max(
                    system["max_abs_diff"][field], abs(double(r) - double(c))
                )
                equal = False
                unexpected_diff = True
        system["bit_equal_states"] += equal
        if unexpected_diff and len(examples) < EXAMPLES:
            examples.append(f"{key[0]} {key[1]} differs")
    keys = [k for k in new_system(fields) if isinstance(new_system(fields)[k], int)]
    totals = {k: sum(s[k] for s in systems.values()) for k in keys}
    for k in ("bit_different", "value_only_in_reference", "value_only_in_candidate"):
        totals[k] = {f: sum(s[k][f] for s in systems.values()) for f in fields}
    same_placement = (
        totals["placed_by_both"] > 0
        and totals["placed_by_reference_only"] == 0
        and totals["placed_by_candidate_only"] == 0
    )
    bit_exact_on_defined_fields = (
        same_placement
        and not any(totals["bit_different"].values())
        and not any(totals["value_only_in_reference"].values())
        and not any(totals["value_only_in_candidate"].values())
    )
    return {
        "fields": fields,
        "totals": totals,
        "bit_exact": same_placement and totals["bit_equal_states"] == totals["placed_by_both"],
        "bit_exact_on_defined_fields": bit_exact_on_defined_fields,
        "per_system": dict(sorted(systems.items())),
        "examples": examples,
    }


def main(argv=None):
    args = arguments(argv)
    if args.mode == "measure":
        bench.require_existing_results(args.output, "rtklib-ephemeris")
    root = Path(args.root)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    products = {"broadcast": Path(args.nav), "sp3": root / SP3}
    lists = {}
    for product, path in products.items():
        tokens = satellites_in_nav(path) if product == "broadcast" else satellites_in_sp3(path)
        lists[product] = work / f"{product}-satellites.txt"
        lists[product].write_text("\n".join(tokens) + "\n", encoding="ascii")
    implementations = {
        "rtklib-demo5-stock": args.rtklib_stock,
        "rtklib-demo5-reference-arithmetic": args.rtklib_reference,
        "sidereon": args.sidereon,
    }

    timings, agreement = [], {}
    for product, path in products.items():
        if args.mode in ("all", "measure"):
            for kind in ("epoch", "day"):
                for name, binary in implementations.items():
                    for record in bench.warm(name, [binary, "warm", product, kind, path,
                                                    lists[product], *PLANS[kind]]):
                        record["measurement"] = f"{product}_{record['measurement']}"
                        timings.append(record)
            for name, binary in implementations.items():
                timings.append(bench.cold(name, f"{product}_cold",
                                          [binary, "cold", product, path, lists[product]],
                                          COLD_REPETITIONS))
        if args.mode in ("all", "agreement"):
            dumps = {}
            for name, binary in implementations.items():
                dumps[name] = work / f"{product}-{name}.txt"
                bench.run_dump([binary, "dump", product, path, lists[product], dumps[name]])
            reference = dumps["rtklib-demo5-reference-arithmetic"]
            agreement[product] = {
                f"{name}_vs_rtklib-demo5-reference-arithmetic": compare(product, reference,
                                                                        dumps[name])
                for name in implementations
                if name != "rtklib-demo5-reference-arithmetic"
            }

    version = next(
        line.split('"')[1]
        for line in (root / "crates/sidereon-core/Cargo.toml").read_text().splitlines()
        if line.startswith("version")
    )
    reference_meta = {
        "library": "RTKLIB demo5 (rtklibexplorer/RTKLIB)",
        "functions": {"broadcast": "satposs(t, obs, n, nav, EPHOPT_BRDC, ...) after "
                      "readrnx and uniqnav",
                      "sp3": "peph2pos(t, sat, nav, 0, ...) after readsp3(path, nav, 0)"},
        **json.loads(Path(args.build).read_text()),
    }
    sidereon_meta = {
        "crate": "sidereon-core",
        "version": version,
        "commit": args.sidereon_commit,
        "build": "cargo +1.98.1 build --release (default features, default release "
        "profile, dependency versions from the repository Cargo.lock)",
        "functions": {
            "broadcast": "ephemeris::BroadcastEphemeris::from_nav, then per satellite "
            "EphemerisSource::try_transmit_epoch_clock_at_epoch_query at t - P/c, "
            "EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query "
            "and ObservableEphemerisSource::velocity_selected_at_epoch_query at that "
            "epoch less the clock, records selected at t; epochs as RtklibEpoch",
            "sp3": "ephemeris::Sp3::parse, then Sp3::position_rtklib(sat, epoch)",
        },
    }
    measurements_meta = {
        "epoch": "every listed satellite at one epoch; samples cycle through the day",
        "day": "every listed satellite at all 2880 epochs",
        "cold": "wall time of a new process that reads the product and places every "
        "satellite at the first epoch",
        "untimed": "product reading and parsing (part of cold)",
        "measure_command": "benchmarks/reference-comparison/rtklib-ephemeris/run.sh --measure",
        "plans": PLANS,
        "cold_repetitions": COLD_REPETITIONS,
        "plan_fields": ["warmup_calls", "min_samples", "max_samples", "min_total_ms"],
    }
    generated_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    host_info = bench.host()

    if args.mode == "measure":
        bench.update_results_with_timings(
            args.output,
            "rtklib-ephemeris",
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
            print(f"{record['implementation']:36s} {record['measurement']:16s} "
                  f"median={s['median'] / 1e6:10.4f} ms iqr={s['iqr'] / 1e6:9.4f} ms n={s['n']}")
        return

    wtzr = json.loads(Path(args.inputs).read_text())
    document = {
        "row": "rtklib-ephemeris",
        "description": "satellite placement for every satellite at every 30 s epoch of "
        "2020-06-25: RTKLIB demo5 satposs (broadcast) and peph2pos (SP3) against "
        "Sidereon's broadcast and SP3 placement",
        "reference": reference_meta,
        "sidereon": sidereon_meta,
        "inputs": {
            "broadcast": wtzr["navigation"],
            "sp3": {"path": SP3, "sha256": bench.sha256(products["sp3"]),
                    "product": "CODE MGEX final orbits and clocks, 5 min, GPS time"},
            "epochs": "2880: 2020-06-25 00:00:00 to 23:59:30 GPST every 30 s",
            "satellites": {product: lists[product].read_text().split() for product in lists},
            "broadcast_pseudorange_m": 22000000.0,
        },
        "measurements": measurements_meta,
        "agreement": {
            "reference": "rtklib-demo5-reference-arithmetic",
            "method": "for every epoch and satellite: whether a state is placed, and the "
            "binary64 bits of position, velocity, clock (and, for SP3, clock rate). A "
            "broadcast state RTKLIB satposs places but RTKLIB satexclude rejects "
            "(unhealthy, or ephemeris variance above MAX_VAR_EPH) agrees with no state. "
            "An SP3 clock rate where RTKLIB peph2pos has a clock at t but none at t + 1 ms "
            "(so peph2pos forms (0 - dtss) / 1e-3 against its missing-clock sentinel) "
            "agrees with an absent candidate clock rate. The row fails unless placement "
            "agrees and every other compared field matches the reference-arithmetic build "
            "bit for bit, with no omitted or extra values.",
            "results": agreement,
        },
        "timings": timings,
        "host": host_info,
        "generated_utc": generated_utc,
    }
    sidereon = {product: agreement[product]["sidereon_vs_rtklib-demo5-reference-arithmetic"]
                for product in agreement}
    document["agreement"]["status"] = (
        "pass" if all(r["bit_exact_on_defined_fields"] for r in sidereon.values())
        else "fail"
    )
    bench.write_results(args.output, document)
    for product, results in agreement.items():
        for name, result in results.items():
            print(f"{product} {name}: bit_exact={result['bit_exact']} "
                  f"defined_fields={result['bit_exact_on_defined_fields']} "
                  f"{json.dumps(result['totals'])}")
    for record in timings:
        s = record["summary"]
        print(f"{record['implementation']:36s} {record['measurement']:16s} "
              f"median={s['median'] / 1e6:10.4f} ms iqr={s['iqr'] / 1e6:9.4f} ms n={s['n']}")
    print(f"agreement status: {document['agreement']['status']}")
    if document["agreement"]["status"] != "pass":
        sys.exit(1)


if __name__ == "__main__":
    main()
