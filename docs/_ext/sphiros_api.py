"""Generates the API reference pages (build ticket 16): api/_generated/<module>.rst for every module
directory of src/, listing what each of its files declares.

Breathe's `doxygenfile` cannot serve here: a file's classes sit inside namespaces, and rendering the
namespaces from every file declares `sphiros` many times over (Sphinx's C++ domain is global). So the
pages are built from Doxygen's XML (doc_doxygen runs first, SPHIROS_DOXYGEN_XML): each class, struct
and concept with its location, and each namespace-scope function, alias, enum and constant, grouped by
the file that declares it, one Breathe directive each. Internals are left out: the `detail` and
anonymous namespaces, template specialisations and nested types (shown inside their class). The
complete reference, internals included, is Doxygen's own HTML (developer/cpp_reference.rst).

The module summaries are those of the architecture (spec §2); a new module needs one here.
"""
import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from _write import write_if_changed

DOCS = Path(__file__).resolve().parents[1]
SRC = DOCS.parent / "src"
OUT = DOCS / "api" / "_generated"

MODULES = {  # in dependency order, innermost first
    "common": "``Real``, small tensors, ``TypeList`` and ``TypeTable``, parameter declarations, the "
              "dissipation settings.",
    "particles": "The ``Particles<D>`` store, the field descriptors, the (Part, cell) sort and the host "
                 "``PointCloud``.",
    "eos": "The equations of state, their CRTP base, the ``EOSType`` concept and the type list.",
    "material_models": "The material models, their base, concept and type list.",
    "kernels": "The smoothing kernels, their base, concept and type list.",
    "neighbour_search": "Exact symmetric neighbour search: the ArborX BVH, the distributed tree for MPI "
                        "send-lists, and the brute force for tests.",
    "ghosts": "Ghost Particles: the MPI halo, mirror planes and the ghost refresh.",
    "spatial_solvers": "The rate evaluation (the spatial solver) and the density initialiser.",
    "time_integrators": "The leapfrog.",
    "io": "VTKHDF files: the writer, the reader and the host staging.",
    "input": "The strict YAML parser, the parsed input and the initial Particles.",
    "driver": "The time loop, the start-up dispatch, the partition, observers, checkpoints and the "
              "command line.",
}
MEMBER_DIRECTIVES = {"function": "doxygenfunction", "typedef": "doxygentypedef", "enum": "doxygenenum",
                     "variable": "doxygenvariable"}


def _public(name):
    """Not an internal: no `detail` or anonymous namespace (the HTML reference shows those), no
    template specialisation."""
    return "::detail" not in name and "anonymous_namespace" not in name and "<" not in name


def _relative(location):
    path = Path(location)
    try:
        return path.resolve().relative_to(SRC.resolve()).as_posix()
    except ValueError:
        return location  # STRIP_FROM_PATH already made it relative to src/


def entities(xml_dir):
    """{file relative to src/: [(order key, directive, name, signature or None)]} from Doxygen's XML."""
    by_file = defaultdict(list)
    namespaces = set()
    for path in xml_dir.glob("namespace*.xml"):
        namespaces.add(ET.parse(path).find("compounddef/compoundname").text)
    for path in sorted(xml_dir.glob("*.xml")):
        if not path.name.startswith(("class", "struct", "concept", "namespace")):
            continue
        compound = ET.parse(path).find("compounddef")
        kind, name = compound.get("kind"), compound.find("compoundname").text
        if kind in ("class", "struct", "concept"):
            scope = name.rsplit("::", 1)[0] if "::" in name else ""
            location = compound.find("location")
            if _public(name) and scope in namespaces and location is not None:
                line = int(location.get("line", 0))
                by_file[_relative(location.get("file"))].append((line, f"doxygen{kind}", name, None))
        elif kind == "namespace" and _public(name + "::"):
            members = [m for m in compound.iter("memberdef") if m.get("kind") in MEMBER_DIRECTIVES]
            counts = defaultdict(int)
            for m in members:
                counts[m.find("name").text] += 1
            for m in members:
                short = m.find("name").text
                location = m.find("location")
                if location is None:
                    continue
                signature = None
                if m.get("kind") == "function" and counts[short] > 1:  # overloads need their arguments
                    signature = (m.find("argsstring").text or "()").split(")")[0] + ")"
                by_file[_relative(location.get("file"))].append(
                    (int(location.get("line", 0)), MEMBER_DIRECTIVES[m.get("kind")], f"{name}::{short}", signature))
    return by_file


def generate(app=None):
    xml_dir = Path(os.environ.get("SPHIROS_DOXYGEN_XML", ""))
    if not (xml_dir / "index.xml").exists():
        raise RuntimeError(f"sphiros_api: no Doxygen XML in '{xml_dir}' (set SPHIROS_DOXYGEN_XML, run doxygen)")
    OUT.mkdir(parents=True, exist_ok=True)
    found = sorted(p.name for p in SRC.iterdir() if p.is_dir())
    missing = sorted(set(found) - set(MODULES))
    if missing:
        raise RuntimeError(f"sphiros_api: describe the new module(s) {missing} in {__file__}")
    by_file = entities(xml_dir)
    for module, summary in MODULES.items():
        title = f"``{module}``"
        lines = [title, "=" * len(title), "", summary, ""]
        for f in sorted(p for p in (SRC / module).iterdir() if p.suffix in (".hpp", ".cpp")):
            rel = f"{module}/{f.name}"
            items = sorted(set(by_file.get(rel, [])))
            if not items:
                continue
            heading = f"``{rel}``"
            lines += [heading, "-" * len(heading), ""]
            for _, directive, name, signature in items:
                target = name + (signature or "")
                lines += [f".. {directive}:: {target}", ""]  # members: breathe_default_members
        write_if_changed(OUT / f"{module}.rst", "\n".join(lines))


def setup(app):
    app.connect("builder-inited", generate)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
