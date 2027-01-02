#!/usr/bin/env python3
"""Check the packed crates that `cargo package` wrote to target/package.

crates.io refuses a crate above 10 MB. Tests, benchmarks, examples, generators
and changelogs stay in the git repository. Every other tracked file of the crate
has to be in the package unchanged. Run from the repository root after
`cargo package -p trust-region-least-squares -p sidereon-core -p sidereon`.
"""

import json
import os
import re
import subprocess
import sys
import tarfile

LIMIT = 8_000_000
CRATES = ("trust-region-least-squares", "sidereon-core", "sidereon")
REPOSITORY_ONLY = re.compile(
    r"^(tests|benches|examples|fixtures-generators|scripts)/|^CHANGELOG\.md$"
    # modules that only a test build compiles
    r"|^src/(.*/)?(tests/.*|tests\.rs|[^/]*_tests\.rs|test_[^/]*\.rs)$"
    r"|^src/measurement_oracle\.rs$|^src/spp/[^/]*_certificate\.rs$"
)
# cargo writes these itself, the manifest in a normalized form
WRITTEN_BY_CARGO = {".cargo_vcs_info.json", "Cargo.lock", "Cargo.toml", "Cargo.toml.orig"}

metadata = json.loads(
    subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--no-deps"])
)
packages = {package["name"]: package for package in metadata["packages"]}
problems = []
for crate in CRATES:
    package = packages[crate]
    folder = os.path.dirname(package["manifest_path"])
    name = f"{crate}-{package['version']}"
    path = os.path.join(metadata["target_directory"], "package", f"{name}.crate")
    with tarfile.open(path) as archive:
        packed = {}
        for member in archive:
            if member.isfile():
                if not member.name.startswith(f"{name}/"):
                    problems.append(f"{name} contains {member.name} outside its root")
                    continue
                packed[member.name[len(name) + 1:]] = archive.extractfile(member).read()
    if not packed.get("LICENSE", b"").strip():
        problems.append(f"{name} needs a nonempty LICENSE at its root")
    listed = subprocess.check_output(["git", "-C", folder, "ls-files", "-z"], text=True)
    tracked = [file for file in listed.split("\0") if file]
    wanted = {file for file in tracked if not REPOSITORY_ONLY.search(file)} - WRITTEN_BY_CARGO
    size = os.path.getsize(path)
    print(f"{name}: {size / 1e6:.2f} MB, {len(packed)} files")
    if size > LIMIT:
        problems.append(f"{name} is larger than {LIMIT / 1e6:.0f} MB")
    problems += [f"{name} contains {file}" for file in sorted(packed.keys() - wanted - WRITTEN_BY_CARGO)]
    for file in sorted(wanted):
        with open(os.path.join(folder, file), "rb") as source:
            if packed.get(file) != source.read():
                problems.append(f"{name} lacks {file}, or has other bytes")
for problem in problems:
    print(f"error: {problem}")
sys.exit(1 if problems else 0)
