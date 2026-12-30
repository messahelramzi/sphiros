#!/usr/bin/env python3
"""The input reference (docs/user/input.rst) documents every key the parser accepts, and only those.

Usage: check_input_reference.py <repository root>

A key is documented by a Sphinx `.. confval:: <path>` entry, where <path> is the key's place in the
file, dotted, with [] for list items (`parts[].eos`, `boundaries.mirror_planes[].type`). The keys come
from src/:

  * every `checkKeys(node, entry, {...})` list in src/input/parse.cpp, placed by the parse function
    it sits in (PLACES below: a new parse function must be placed there, or this check fails);
  * the top-level sections (kSections);
  * the parameters of every EOS, material-model and kernel type (`params{{required("..."), ...}}`),
    under `eos[]`, `material_models[]` and `solver.kernel`.

The type names (`name = "IdealGas"`), the kernel names (snake case) and the selectable output fields
(field_descriptors.hpp) must each appear in the page as ``literal`` text.

Every entry is either `:type: ..., required` or has a `:default:`. A default written as a literal number
or boolean (``1.2``, ``true``) must equal the code's: the struct member of the key's name in
input/simulation_input.hpp or common/dissipation.hpp, or the type's `optional("name", value)`.
Exits 1 and lists what is missing or stale.
"""

import re
import sys
from pathlib import Path

# Where the keys of each checkKeys list land: per parse function, one place per list in source order;
# a tuple places one list at several paths.
PLACES = {
    "run": [],  # kSections, read above
    "parseSimulation": ["simulation"],
    "addInstance": [],  # eos[] and material_models[]: name, type and the type's params (below)
    "parseParts": ["parts[]"],
    "parseParticles": ["particles"],
    "parseLattice": ["particles.lattice[]", "particles.lattice[].state"],
    "parseFile": ["particles.file", "particles.file.part_map.<id>"],
    "parseSolver": [
        "solver",
        "solver.kernel",
        "solver.dissipation",
        "solver.initial_density",
        "solver.initial_density",
    ],
    "parseTime": ["time_integration"],
    "parseBoundaries": ["boundaries", "boundaries.periodic[]", "boundaries.mirror_planes[]"],
    "parseEvery": [("output.every", "checkpoint.every")],  # shared by both sections
    "parseOutput": ["output"],
    "parseCheckpoint": ["checkpoint"],
}


def _strings(text):
    return re.findall(r'"([^"\\]*)"', text)


def _balanced(text, start, open_char="{", close_char="}"):
    """The text from text[start] (an open_char) to its matching close_char, inclusive."""
    depth = 0
    for i in range(start, len(text)):
        depth += {open_char: 1, close_char: -1}.get(text[i], 0)
        if depth == 0:
            return text[start : i + 1]
    raise ValueError("unbalanced " + open_char)


def parser_keys(root):
    """Every documented path the parser accepts, from parse.cpp and the type headers."""
    src = (root / "src" / "input" / "parse.cpp").read_text()
    keys, problems = set(), []

    sections = re.search(r"kSections\{(.*?)\};", src, re.S)
    keys.update(_strings(sections.group(1)))

    # Function bodies (a definition `Parser::name(...) {` or an in-class member) and their key lists:
    # each `checkKeys(node, entry, {...})` call's literal list. Lists held in variables (run's
    # kSections, addInstance's name + type + params) are read separately.
    lists = {}
    for m in re.finditer(r"(?:Parser::)?\b(\w+)\([^;{]*\)\s*(?:const\s*)?\{", src):
        if m.group(1) in lists:
            continue
        body = _balanced(src, m.end() - 1)
        if "checkKeys(" in body and m.group(1) != "checkKeys":
            lists[m.group(1)] = [
                _strings(_balanced(body, body.index("{", c.end())))
                for c in re.finditer(r"checkKeys\((?=[^;]*\{)", body)
            ]
    for name in sorted(set(lists) - set(PLACES)):
        problems.append(f"parse.cpp: {name}() checks keys but is not placed in PLACES of {Path(__file__).name}")
    for name, places in PLACES.items():
        found = lists.get(name)
        if found is None:
            problems.append(f"parse.cpp: no function {name}() checks keys (update PLACES)")
        elif len(found) != len(places):
            problems.append(f"parse.cpp: {name}() has {len(found)} checkKeys lists, PLACES places {len(places)}")
        else:
            for place, keys_of_call in zip(places, found):
                for at in place if isinstance(place, tuple) else (place,):
                    keys.update(f"{at}.{k}" for k in keys_of_call)

    keys.update({"eos[].name", "eos[].type", "material_models[].name", "material_models[].type"})
    for family, folder in (("eos[]", "eos"), ("material_models[]", "material_models"), ("solver.kernel", "kernels")):
        for header in sorted((root / "src" / folder).glob("*.hpp")):
            for params in re.findall(r"params\{\{(.*?)\}\};", header.read_text(), re.S):
                keys.update(f"{family}.{p}" for p in re.findall(r'(?:required|optional)\w*\("(\w+)"', params))
    return keys, problems


TYPE_NAME = re.compile(r'static constexpr const char\* name = "(\w+)";')


def type_names(root, folder):
    return {n for header in (root / "src" / folder).glob("*.hpp") for n in TYPE_NAME.findall(header.read_text())}


def literals(root):
    """Names that must appear as ``literal`` text: types, kernels and selectable output fields."""
    names = type_names(root, "eos") | type_names(root, "material_models")
    # Kernels are written in snake case, as the parser matches them.
    names.update(re.sub(r"(?<!^)(?=[A-Z])", "_", n).lower() for n in type_names(root, "kernels"))
    fields = (root / "src" / "particles" / "field_descriptors.hpp").read_text()
    names.update(re.findall(r'\{FieldId::\w+,\s*"(\w+)",[^}]*OutputFlag::Selectable\}', fields))
    return names


def code_defaults(root):
    """{name: default text} from the parsed-input structs and the types' optional parameters."""
    found = {}
    for header in ("input/simulation_input.hpp", "common/dissipation.hpp"):
        text = (root / "src" / header).read_text()
        for name, value in re.findall(r"\b(\w+)\s*=\s*([-+0-9.eE]+|true|false)\s*[,;]", text):
            found.setdefault(name, value)
    for folder in ("eos", "material_models", "kernels"):
        for header in (root / "src" / folder).glob("*.hpp"):
            found.update(re.findall(r'optional\w*\("(\w+)",\s*([-+0-9.eE]+)[,)]', header.read_text()))
    return found


def default_problems(text, page):
    """Entries with neither `required` nor a default, and literal defaults that differ from the code."""
    problems = []
    defaults = code_defaults(page.parents[2])
    for key, options in re.findall(r"^\.\. confval:: (\S+)\s*\n((?:   :\w+:.*\n)*)", text, re.M):
        kind = re.search(r":type: (.*)", options)
        default = re.search(r":default: (.*)", options)
        if not default:
            if not (kind and kind.group(1).rstrip().endswith("required")):
                problems.append(f"`{key}`: neither required nor a :default:")
            continue
        literal = re.fullmatch(r"``([-+0-9.eE]+|true|false)``", default.group(1).strip())
        if not literal:
            continue
        leaf = key.rsplit(".", 1)[-1]
        code = defaults.get(leaf)
        if code is None:
            problems.append(f"`{key}`: documented default {literal.group(1)}, none found in the code")
        elif (code in ("true", "false") or literal.group(1) in ("true", "false")) and code != literal.group(1):
            problems.append(f"`{key}`: documented default {literal.group(1)}, the code's is {code}")
        elif code not in ("true", "false") and float(code) != float(literal.group(1)):
            problems.append(f"`{key}`: documented default {literal.group(1)}, the code's is {code}")
    return problems


def main(root):
    page = root / "docs" / "user" / "input.rst"
    text = page.read_text() if page.exists() else ""
    documented = set(re.findall(r"^\.\. confval:: (\S+)\s*$", text, re.M))
    keys, problems = parser_keys(root)
    problems += [f"{page.relative_to(root)}: no `.. confval:: {k}`" for k in sorted(keys - documented)]
    problems += [
        f"{page.relative_to(root)}: `.. confval:: {k}` is not a key the parser accepts"
        for k in sorted(documented - keys)
    ]
    problems += [
        f"{page.relative_to(root)}: ``{n}`` is not mentioned" for n in sorted(literals(root)) if f"``{n}``" not in text
    ]
    problems += [f"{page.relative_to(root)}: {p}" for p in default_problems(text, page)]
    for p in problems:
        print(p)
    print(f"{len(keys)} keys, {len(documented)} documented, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
