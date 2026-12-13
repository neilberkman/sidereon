"""Select only the pinned Orekit and Hipparchus archives."""
import hashlib
import os
from pathlib import Path
import sys


archives = {}
for entry in sys.argv[1].split(os.pathsep):
    path = Path(entry)
    for jar in path.parent.glob("*.jar") if path.name == "*" else [path]:
        archives[jar.name] = jar

verified = []
for line in Path(__file__).with_name("jars.sha256").read_text().splitlines():
    digest, name = line.split()
    if name not in archives or hashlib.sha256(archives[name].read_bytes()).hexdigest() != digest:
        sys.exit(f"Expected {name} with SHA-256 {digest}")
    verified.append(str(archives[name]))
print(os.pathsep.join(verified))
