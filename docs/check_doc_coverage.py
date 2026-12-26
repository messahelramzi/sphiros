#!/usr/bin/env python3
"""Fails when an entity of src/ has no Doxygen comment: every file, every class, struct and concept, and
every member and namespace-scope function, alias, enum and constant, private ones included. The
`detail` namespaces (device functors and type-list helpers) are exempt.

Run by the doc_doxygen target on Doxygen's XML: check_doc_coverage.py <xml directory>.
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def documented(element):
    return any(element.find(tag) is not None and "".join(element.find(tag).itertext()).strip()
               for tag in ("briefdescription", "detaileddescription"))


def location(element):
    loc = element.find("location")
    return f"{loc.get('file')}:{loc.get('line')}" if loc is not None else "?"


def missing(xml_dir):
    found = []
    for path in sorted(xml_dir.glob("*.xml")):
        compound = ET.parse(path).find("compounddef")
        if compound is None:
            continue
        kind, name = compound.get("kind"), compound.find("compoundname").text
        if "::detail" in name or kind in ("dir", "page"):
            continue
        if kind == "file":
            if name.endswith((".hpp", ".cpp")) and not documented(compound):
                found.append(f"{location(compound)}: file {name}")
            continue
        if kind != "namespace" and "<" not in name and not documented(compound):
            found.append(f"{location(compound)}: {kind} {name}")
        for member in compound.iter("memberdef"):
            if not documented(member):
                found.append(f"{location(member)}: {member.get('kind')} {name}::{member.find('name').text}")
    return sorted(set(found))


def main():
    gaps = missing(Path(sys.argv[1]))
    for gap in gaps:
        print(f"undocumented: {gap}")
    if gaps:
        print(f"check_doc_coverage: {len(gaps)} undocumented entities (see docs/developer/cpp_reference.rst)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
