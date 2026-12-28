#!/usr/bin/env python3
"""Check the feature list of sidereon-core against its public interface.

The list is `crates/sidereon-core/interface/features.tsv`, with the public items
that are no feature of their own in `support.tsv` beside it.

    python3 scripts/interface-features.py --check   compare the files with the sources
    python3 scripts/interface-features.py --write   renew the digests in features.tsv
    python3 scripts/interface-features.py --items   print every public item with its members

The public interface is read from the sources, so no compiler is needed. A
public item is a function, type, trait, constant or static that can be reached
from the crate root through public modules and re-exports, or a public function
or constant of an `impl` block of such a type. It is named by its shortest
public path; of several equally short paths the first in alphabetical order
counts, and the prelude only when there is no other path. A type that is public
only through an alias has the path of the alias. Items hidden from the
documentation and items for tests only are left out.

An item line of a digest is the path of the item. For a struct, a union or an
enum its sorted public fields or variants follow, for a trait its functions,
types and constants. A variant with named fields adds `Variant.field` for each
of them; a variant with unnamed fields is written with their number, `Variant(2)`.
"""

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "crates" / "sidereon-core"
SOURCE = ROOT / "src"
FEATURES = ROOT / "interface" / "features.tsv"
SUPPORT = ROOT / "interface" / "support.tsv"
FEATURE_HEADER = "feature\tdigest\ttitle\titems"
SUPPORT_HEADER = "item\treason"

# Conditions of `#[cfg]` with a fixed answer. Any other condition, such as a
# target, may hold, and the item counts.
CONDITIONS = {
    "test": False,
    "sidereon_repo_tests": False,
    "sgp4_oracle_built": False,
    "debug_assertions": True,
    'feature="parallel"': True,
    'feature="mmap"': True,
    'feature="sgp4-debug-oracle"': False,
    'feature="exact-cache-test-failpoints"': False,
    'feature="test-replays"': False,
    'feature="orbit-scoring-fuzz"': False,
}

TOKEN = re.compile(
    r"""
      (?P<skip>\s+|//[^\n]*)
    | (?P<block>/\*)
    | (?P<raw>(?:b|c|br|cr)?r(?P<hashes>\#*)"(?:.|\n)*?"(?P=hashes))
    | (?P<string>[bc]?"(?:\\(?:.|\n)|[^"\\])*")
    | (?P<char>b?'(?:\\(?:u\{[^}]*\}|x[0-9a-fA-F]{2}|.)|[^\\'])')
    | (?P<word>(?:r\#)?[^\W\d]\w*)
    | (?P<lifetime>'\w+)
    | (?P<number>\d\w*(?:\.\d\w*)?)
    | (?P<mark>::|->|=>|.)
    """,
    re.VERBOSE,
)
OPEN = {"(": ")", "[": "]", "{": "}"}
CLOSE = set(OPEN.values())


class SourceError(Exception):
    """The sources have a form that the scan does not read."""


def tokenize(text):
    tokens = []
    at = 0
    while at < len(text):
        found = TOKEN.match(text, at)
        if found is None:
            raise SourceError(f"unreadable text at offset {at}")
        at = found.end()
        kind = found.lastgroup
        if kind == "block":
            depth = 1
            while depth:
                edge = re.compile(r"/\*|\*/").search(text, at)
                if edge is None:
                    raise SourceError("a block comment does not end")
                depth += 1 if edge.group() == "/*" else -1
                at = edge.end()
        elif kind != "skip":
            word = found.group()
            tokens.append(word[2:] if kind == "word" and word.startswith("r#") else word)
    # The partner of every bracket, so that a body is passed in one step.
    partner = {}
    stack = []
    for index, token in enumerate(tokens):
        if token in OPEN:
            stack.append(index)
        elif token in CLOSE:
            if not stack or OPEN[tokens[stack[-1]]] != token:
                raise SourceError(f"unbalanced `{token}`")
            start = stack.pop()
            partner[start] = index
    if stack:
        raise SourceError("a bracket does not close")
    return tokens, partner


def split_list(tokens, partner, start, end):
    """The ranges between the commas of a list, angle brackets respected."""
    parts = []
    first = at = start
    angle = 0
    while at < end:
        token = tokens[at]
        if token in OPEN:
            at = partner[at]
        elif token == "<":
            angle += 1
        elif token == ">":
            angle -= 1
        elif token == "," and angle == 0:
            parts.append((first, at))
            first = at + 1
        at += 1
    if first < end:
        parts.append((first, end))
    return parts


def condition(tokens, partner, start, end):
    """True, False, or None for a condition that may hold."""
    word = tokens[start]
    if end - start > 1 and tokens[start + 1] == "(":
        inner = split_list(tokens, partner, start + 2, partner[start + 1])
        values = [condition(tokens, partner, *part) for part in inner]
        if word == "not":
            return None if values[0] is None else not values[0]
        if word == "all":
            return False if False in values else None if None in values else True
        if word == "any":
            return True if True in values else None if None in values else False
        raise SourceError(f"unknown condition `{word}`")
    text = "".join(tokens[start:end])
    if text in CONDITIONS:
        return CONDITIONS[text]
    if text.startswith(("target_", "unix", "windows")):
        return None
    raise SourceError(f"condition `{text}` is not in the table of this script")


class Module:
    def __init__(self, path, parent):
        self.path = path
        self.parent = parent
        self.names = {}  # name -> list of (public, definition or import path)
        self.globs = []  # (public, path)

    def add(self, name, public, target):
        self.names.setdefault(name, []).append((public, target))


class Definition:
    def __init__(self, kind, name, members=()):
        self.kind = kind
        self.name = name
        self.members = members
        self.methods = {}
        self.alias = None  # path of the type behind a type alias
        self.home = None  # module of a type alias


class Crate:
    def __init__(self, source):
        self.source = source
        self.impls = []
        self.root = Module((), None)
        self.read_file(self.root, source / "lib.rs", source)
        for module, path, methods in self.impls:
            for target in self.resolve(module, path):
                if isinstance(target, Definition) and target.kind != "fn":
                    target.methods.update(methods)

    def read_file(self, module, file, folder):
        try:
            tokens, partner = tokenize(file.read_text(encoding="utf-8"))
            Reader(self, module, tokens, partner, folder, file.parent).items(0, len(tokens))
        except SourceError as error:
            if getattr(error, "placed", False):
                raise
            placed = SourceError(f"{file.relative_to(self.source.parent)}: {error}")
            placed.placed = True
            raise placed from error

    def resolve(self, module, path, busy=None):
        """The definitions and modules that a path names, seen from a module."""
        busy = busy if busy is not None else set()
        path = list(path)
        first = path[0]
        if first in ("crate", "sidereon_core"):
            places, path = [self.root], path[1:]
        elif first == "self":
            places, path = [module], path[1:]
        elif first == "super":
            places = [module.parent]
            path = path[1:]
            while path and path[0] == "super":
                places, path = [places[0].parent], path[1:]
        else:
            places = [module]
        for name in path:
            places = [
                target
                for place in places
                if isinstance(place, Module)
                for target in self.lookup(place, name, busy)
            ]
        return places

    def lookup(self, module, name, busy):
        key = (module.path, name)
        if key in busy:
            return []
        busy = busy | {key}
        found = []
        for _, target in module.names.get(name, ()):
            targets = [target]
            if isinstance(target, tuple):
                # `use name::Item` in a module that has an item `name` of its own
                # through this very import would turn in a circle.
                targets = self.resolve(module, target, busy)
            found.extend(item for item in targets if item not in found)
        if not found:
            for _, path in module.globs:
                for place in self.resolve(module, path, busy):
                    if isinstance(place, Module):
                        for item in self.lookup(place, name, busy):
                            if item not in found:
                                found.append(item)
        return found

    def public_names(self, module, busy=()):
        """Every public name of a module with its target."""
        if module in busy:
            return
        for name, entries in module.names.items():
            for public, target in entries:
                if not public:
                    continue
                if isinstance(target, tuple):
                    for item in self.resolve(module, target):
                        yield name, item
                else:
                    yield name, target
        for public, path in module.globs:
            if public:
                for place in self.resolve(module, path):
                    if isinstance(place, Module):
                        yield from self.public_names(place, (*busy, module))

    def items(self):
        """Canonical path -> members, for every public item."""
        paths = {}
        kept = {}
        named_by_alias = set()
        queue = [((), self.root, (self.root,))]
        while queue:
            path, module, chain = queue.pop()
            for name, target in self.public_names(module):
                here = (*path, name)
                if isinstance(target, Module):
                    if target not in chain:
                        queue.append((here, target, (*chain, target)))
                else:
                    kept[id(target)] = target
                    paths.setdefault(id(target), set()).add(here)
        # A type without a public path of its own is named by its public alias.
        for key in list(paths):
            alias = kept[key]
            for target in self.resolve(alias.home, alias.alias) if alias.alias else ():
                reachable = id(target) in paths and id(target) not in named_by_alias
                if isinstance(target, Definition) and not reachable:
                    kept[id(target)] = target
                    named_by_alias.add(id(target))
                    paths.setdefault(id(target), set()).update(paths.pop(key))
        self.other_paths = {}
        found = {}
        for key, places in paths.items():
            target = kept[key]
            ordered = sorted(places, key=lambda p: (p[0] == "prelude", len(p), p))
            name = "::".join(ordered[0])
            members = found.setdefault(name, set())
            members.update(target.members)
            for other in ordered[1:]:
                self.other_paths["::".join(other)] = name
            for method in target.methods:
                found.setdefault(f"{name}::{method}", set())
        return found


class Reader:
    """Reads the items of one file or one inline module."""

    def __init__(self, crate, module, tokens, partner, folder, beside):
        self.crate = crate
        self.module = module
        self.tokens = tokens
        self.partner = partner
        self.folder = folder  # where the files of child modules are
        self.beside = beside  # where a `#[path]` starts; None in an inline module
        self.macros = {}  # macros with public items: name -> (parameters, body)

    def attributes(self, at):
        """Position after the attributes, whether the item counts, its path."""
        counts = True
        file = None
        tokens = self.tokens
        while tokens[at : at + 1] == ["#"]:
            start = at + 1
            inner = tokens[start] == "!"
            start += inner
            end = self.partner[start]
            name = tokens[start + 1]
            if not inner:
                if name == "cfg":
                    if condition(tokens, self.partner, start + 3, end - 1) is False:
                        counts = False
                elif name == "doc" and tokens[start + 2 : start + 4] == ["(", "hidden"]:
                    counts = False
                elif name == "path":
                    file = tokens[start + 3].strip('"')
            at = end + 1
        return at, counts, file

    def visibility(self, at):
        if self.tokens[at] != "pub":
            return at, False
        if self.tokens[at + 1] == "(" and self.tokens[at + 2] in ("crate", "super", "self", "in"):
            return self.partner[at + 1] + 1, False
        return at + 1, True

    def pass_item(self, at):
        """Position after the `;` or the body that ends an item."""
        while True:
            token = self.tokens[at]
            if token == ";":
                return at + 1
            if token == "{":
                return self.partner[at] + 1
            at = self.partner[at] + 1 if token in OPEN else at + 1

    def pass_value(self, at):
        """Position after the `;` that ends a constant, an alias or a `use`."""
        while self.tokens[at] != ";":
            at = self.partner[at] + 1 if self.tokens[at] in OPEN else at + 1
        return at + 1

    def body(self, at):
        """Position of the `{` of an item, or None when it ends with `;`."""
        while self.tokens[at] not in ("{", ";"):
            at = self.partner[at] + 1 if self.tokens[at] in OPEN else at + 1
        return at if self.tokens[at] == "{" else None

    def qualifiers(self, at):
        """Position of `fn` after `const`, `async`, `unsafe` and `extern "C"`."""
        tokens = self.tokens
        ahead = at
        while tokens[ahead] in ("const", "async", "unsafe", "extern", "default"):
            ahead += 1
            if tokens[ahead].startswith('"'):
                ahead += 1
        return ahead if tokens[ahead] in ("fn", "trait", "impl") else at

    def items(self, at, end):
        tokens = self.tokens
        while at < end:
            if tokens[at] == ";":
                at += 1
                continue
            at, counts, file = self.attributes(at)
            if at >= end:
                return
            at, public = self.visibility(at)
            at = self.qualifiers(at)
            word = tokens[at]
            name = tokens[at + 1]
            if word == "mod":
                at = self.read_module(at, name, public, counts, file)
            elif word == "use":
                after = self.pass_value(at)
                if counts:
                    self.read_use(at + 1, after - 1, (), public)
                at = after
            elif word == "impl":
                start = self.body(at)
                if counts:
                    self.read_impl(at, start)
                at = self.partner[start] + 1
            elif word in ("fn", "struct", "enum", "union", "trait"):
                after = self.pass_item(at)
                if counts:
                    members = () if word == "fn" else self.members(word, at, after)
                    self.module.add(name, public, Definition(word, name, members))
                at = after
            elif word in ("const", "static", "type"):
                after = self.pass_value(at)
                if name == "mut":
                    name = tokens[at + 2]
                if counts and name != "_":
                    definition = Definition(word, name)
                    definition.home = self.module
                    if word == "type":
                        definition.alias = self.alias(at + 2, after - 1)
                    self.module.add(name, public, definition)
                at = after
            elif word == "extern":
                at = self.pass_item(at)
            elif name == "!":
                start = at + 2
                if tokens[start] not in OPEN:
                    start += 1
                if counts:
                    self.read_macro(word, start)
                at = self.partner[start] + 1
            else:
                raise SourceError(f"unknown item at `{' '.join(tokens[at : at + 8])}`")

    def alias(self, at, end):
        """The path that a type alias stands for; None for any other type."""
        while at < end and self.tokens[at] != "=":
            at += 1
        words = self.tokens[at + 1 : end]
        plain = all(re.fullmatch(r"\w+|::", word) for word in words)
        return tuple(word for word in words if word != "::") if plain and words else None

    def read_macro(self, word, start):
        """Keep a macro that defines public items; expand a call of one."""
        tokens = self.tokens
        inside = tokens[start + 1 : self.partner[start]]
        if word == "macro_rules":
            if "pub" in inside:
                self.macros[tokens[start - 1]] = self.macro(start)
            return
        if "pub" in inside:
            raise SourceError(f"macro `{word}!` may define public items")
        if word not in self.macros:
            return
        names, body = self.macros[word]
        given = split_list(tokens, self.partner, start + 1, self.partner[start])
        values = dict(zip(names, given, strict=True))
        text = []
        for index, token in enumerate(body):
            if token == "$":
                continue
            if index and body[index - 1] == "$":
                text.extend(tokens[slice(*values[token])])
            else:
                text.append(token)
        expanded, partner = tokenize(" ".join(text))
        reader = Reader(self.crate, self.module, expanded, partner, self.folder, self.beside)
        reader.items(0, len(expanded))

    def macro(self, start):
        """Parameter names and body of a macro with one arm and no repetition."""
        tokens = self.tokens
        name = tokens[start - 1]
        end = self.partner[start + 1]
        body = end + 2
        last = self.partner.get(body)
        plain = tokens[last + 1 : self.partner[start]] in ([], [";"])
        inside = tokens[start + 1 : last]
        repeated = any(pair == ("$", "(") for pair in zip(inside, inside[1:]))
        if not plain or repeated:
            raise SourceError(f"macro `{name}!` defines public items in a form not read here")
        names = [
            tokens[first + 1]
            for first, _ in split_list(tokens, self.partner, start + 2, end)
        ]
        return names, tokens[body + 1 : last]

    def read_module(self, at, name, public, counts, file):
        inline = self.tokens[at + 2] == "{"
        after = self.partner[at + 2] + 1 if inline else at + 3
        if not counts:
            return after
        module = Module((*self.module.path, name), self.module)
        self.module.add(name, public, module)
        folder = self.folder / name
        if inline:
            Reader(self.crate, module, self.tokens, self.partner, folder, None).items(
                at + 3, after - 1
            )
        elif file is not None:
            if self.beside is None:
                raise SourceError(f"module `{name}` states a file path in an inline module")
            place = (self.beside / file).resolve()
            self.crate.read_file(module, place, place.parent)
        else:
            places = [self.folder / f"{name}.rs", folder / "mod.rs"]
            found = [place for place in places if place.is_file()]
            if len(found) != 1:
                raise SourceError(f"module `{name}` has {len(found)} files")
            self.crate.read_file(module, found[0], folder)
        return after

    def read_use(self, start, end, prefix, public):
        tokens = self.tokens
        path = list(prefix)
        at = start
        if tokens[at] == "::":
            at += 1
        while at < end:
            token = tokens[at]
            if token == "{":
                for part in split_list(tokens, self.partner, at + 1, self.partner[at]):
                    self.read_use(*part, tuple(path), public)
                return
            if token == "*":
                self.module.globs.append((public, tuple(path)))
                return
            if token == "as":
                name = tokens[at + 1]
                break
            if token != "::":
                path.append(token)
            at += 1
        else:
            name = path[-1]
        if path[-1] == "self" and len(path) > 1:
            path.pop()
            name = path[-1] if name == "self" else name
        # The name of another crate is not a path of this one.
        if name != "_" and path != [name]:
            self.module.add(name, public, tuple(path))

    def members(self, word, at, after):
        tokens = self.tokens
        if word == "trait":
            start = self.body(at)
            return tuple(self.associated(start, any_visibility=True))
        while tokens[at] not in ("{", "(", ";"):
            at += 1
        if tokens[at] == ";":
            return ()
        names = []
        for number, (first, last) in enumerate(
            split_list(tokens, self.partner, at + 1, self.partner[at])
        ):
            first, counts, _ = self.attributes(first)
            if first >= last:
                continue
            if word == "enum":
                if counts:
                    names.extend(self.variant(first, last))
                continue
            first, public = self.visibility(first)
            if counts and public:
                names.append(str(number) if tokens[at] == "(" else tokens[first])
        return tuple(names)

    def variant(self, at, end):
        """The name of a variant with its fields."""
        name = self.tokens[at]
        opening = self.tokens[at + 1] if at + 1 < end else ""
        if opening not in ("{", "("):
            return [name]
        fields = []
        for first, last in split_list(self.tokens, self.partner, at + 2, self.partner[at + 1]):
            first, counts, _ = self.attributes(first)
            if first < last and counts:
                fields.append(self.tokens[first])
        if opening == "(":
            return [f"{name}({len(fields)})"]
        return [name, *(f"{name}.{field}" for field in fields)]

    def associated(self, start, any_visibility=False):
        """Names of the functions, constants and types in a block."""
        at = start + 1
        end = self.partner[start]
        names = []
        while at < end:
            if self.tokens[at] == ";":
                at += 1
                continue
            at, counts, _ = self.attributes(at)
            if at >= end:
                break
            at, public = self.visibility(at)
            at = self.qualifiers(at)
            word = self.tokens[at]
            if word not in ("fn", "const", "type"):
                raise SourceError(f"unknown member `{word}` of a block")
            if counts and (public or any_visibility):
                names.append(self.tokens[at + 1])
            at = self.pass_item(at) if word == "fn" else self.pass_value(at)
        return names

    def read_impl(self, at, start):
        """An `impl` block without a trait adds its public functions to a type."""
        tokens = self.tokens
        at += 1
        if tokens[at] == "<":
            at = self.pass_angles(at)
        path = []
        while at < start:
            token = tokens[at]
            if token in ("for", "&", "!") or token in OPEN:
                return
            if token == "where":
                break
            if token == "<":
                at = self.pass_angles(at)
                continue
            if token != "::":
                path.append(token)
            at += 1
        methods = {name: None for name in self.associated(start)}
        if methods:
            self.crate.impls.append((self.module, tuple(path), methods))

    def pass_angles(self, at):
        depth = 0
        while True:
            token = self.tokens[at]
            depth += (token == "<") - (token == ">")
            at = self.partner[at] + 1 if token in OPEN else at + 1
            if depth == 0:
                return at


def line_of(path, members):
    return " ".join([path, *sorted(members)])


def digest(paths, items):
    lines = sorted(line_of(path, items[path]) for path in paths)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]


def read_table(file, header, problems):
    """The rows of a file as (line number, fields); comments stay out."""
    width = header.count("\t") + 1
    rows = []
    seen_header = False
    for number, line in enumerate(file.read_text(encoding="utf-8").split("\n"), 1):
        if not line or line.startswith("#"):
            continue
        if not seen_header:
            seen_header = True
            if line != header:
                problems.append(f"{file.name}:{number}: the header line must be `{header}`")
            continue
        fields = line.split("\t")
        if len(fields) != width or not all(fields):
            problems.append(f"{file.name}:{number}: a row has {width} filled fields")
            continue
        rows.append((number, fields))
    if rows != sorted(rows, key=lambda row: row[1][0]):
        problems.append(f"{file.name}: the rows are not sorted by their first field")
    names = [fields[0] for _, fields in rows]
    for name in sorted({name for name in names if names.count(name) > 1}):
        problems.append(f"{file.name}: `{name}` has more than one row")
    return rows


def check(crate, items, write):
    problems = []
    places = {}

    def place(path, where):
        if path in items:
            places.setdefault(path, []).append(where)
        elif path in crate.other_paths:
            problems.append(f"{where}: name `{path}` as `{crate.other_paths[path]}`")
        else:
            problems.append(f"{where}: `{path}` is no public item")

    renewed = {}
    for number, (feature, old, title, listed) in read_table(FEATURES, FEATURE_HEADER, problems):
        where = f"features.tsv:{number} {feature}"
        if not re.fullmatch(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*", feature):
            problems.append(f"{where}: a feature is named area.name in lower case")
        if not title.endswith(".") or title != title.strip():
            problems.append(f"{where}: the title is one sentence that ends with a full stop")
        paths = listed.split(" ")
        for path in paths:
            place(path, where)
        if all(path in items for path in paths):
            new = digest(paths, items)
            if new != old:
                renewed[feature] = new
                if not write:
                    problems.append(f"{where}: digest {old} is old, the items give {new}")

    for number, (path, reason) in read_table(SUPPORT, SUPPORT_HEADER, problems):
        where = f"support.tsv:{number}"
        if not reason.endswith("."):
            problems.append(f"{where}: the reason is one sentence that ends with a full stop")
        if path.endswith("::*"):
            inside = [item for item in items if item.startswith(path[:-1]) or item == path[:-3]]
            if not inside:
                problems.append(f"{where}: `{path}` covers no public item")
            for item in inside:
                place(item, where)
        else:
            place(path, where)

    for path in sorted(items):
        found = places.get(path, [])
        if not found:
            problems.append(f"`{path}` is in neither features.tsv nor support.tsv")
        elif len(found) > 1:
            problems.append(f"`{path}` is named more than once: {', '.join(found)}")

    if write and renewed:
        lines = FEATURES.read_text(encoding="utf-8").split("\n")
        for index, line in enumerate(lines):
            fields = line.split("\t")
            if not line.startswith("#") and len(fields) == 4 and fields[0] in renewed:
                fields[1] = renewed[fields[0]]
                lines[index] = "\t".join(fields)
        FEATURES.write_text("\n".join(lines), encoding="utf-8")
        print(f"{len(renewed)} digests renewed")
    return problems


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("--check", "--write", "--items"):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        crate = Crate(SOURCE)
        items = crate.items()
    except SourceError as error:
        print(f"interface-features: {error}", file=sys.stderr)
        return 1
    if sys.argv[1] == "--items":
        for path in sorted(items):
            print(line_of(path, items[path]))
        return 0
    problems = check(crate, items, sys.argv[1] == "--write")
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"interface-features: {len(problems)} problems", file=sys.stderr)
        return 1
    print(f"interface-features: {len(items)} public items, every one in the lists")
    return 0


if __name__ == "__main__":
    sys.exit(main())
