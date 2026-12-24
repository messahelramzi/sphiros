"""The 1D validation gates (spec §12, build ticket 11), on each case's resolution ladder:

  - the observed convergence order of ρ and p is at least 0.5;
  - the pressure L1 is no worse than the Fortran's + 10% at every rung (cases 01–03);
  - no L1 of ρ, v, p, u regresses by more than 5% against baseline_1d.json.

The default settings are gated. Cases 02 and 03 also run with conductivity_across_parts false, and
every case with the density summation; those runs are reported (validation_1d_report.md in the work
directory), not gated. Set SPHIROS_UPDATE_BASELINE=1 to rewrite the baseline from this run.
"""
import json
import os
from pathlib import Path

import pytest

from cases_1d import CASES
from harness import FIELDS, errors, fortran_pressure_error, order_of_convergence, run

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "baseline_1d.json"
ORDER_MIN = 0.5
FORTRAN_MARGIN = 1.10
REGRESSION_MARGIN = 1.05

_cache = {}


def ladder(case, work, **options):
    """{N: {field: L1}} over the case's ladder, run once per session."""
    key = (case.name, tuple(sorted(options.items())))
    if key not in _cache:
        _cache[key] = {case.particles(r): errors(case, run(case, r, work, **options)) for r in case.ladder}
    return _cache[key]


@pytest.fixture(scope="session")
def work(tmp_path_factory):
    path = os.environ.get("SPHIROS_VALIDATION_DIR")
    return Path(path) if path else tmp_path_factory.mktemp("validation_1d")


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("field", ["rho", "p"])
def test_convergence_order(name, field, work):
    results = ladder(CASES[name], work)
    ns = sorted(results)
    order = order_of_convergence(ns, [results[n][field] for n in ns])
    assert order >= ORDER_MIN, f"{name}: observed order of {field} is {order:.3f}"


@pytest.mark.parametrize("name", [n for n in CASES if CASES[n].fortran])
def test_pressure_no_worse_than_the_fortran(name, work):
    case = CASES[name]
    results = ladder(case, work)
    for n in sorted(results):
        ours, theirs = results[n]["p"], fortran_pressure_error(case, n)
        assert ours <= FORTRAN_MARGIN * theirs, f"{name} N={n}: p L1 {ours:.4e} > 1.1 × Fortran {theirs:.4e}"


@pytest.mark.parametrize("name", CASES)
def test_no_regression_against_the_stored_values(name, work):
    results = {str(n): v for n, v in ladder(CASES[name], work).items()}
    if os.environ.get("SPHIROS_UPDATE_BASELINE"):
        stored = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
        stored[name] = results
        BASELINE.write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n")
        pytest.skip("baseline updated")
    stored = json.loads(BASELINE.read_text())[name]
    for n, fields in stored.items():
        for field in FIELDS:
            assert results[n][field] <= REGRESSION_MARGIN * fields[field], (
                f"{name} N={n}: {field} L1 {results[n][field]:.4e} regressed past 1.05 × {fields[field]:.4e}")


def test_report(work):
    """Writes the L1 table of every case and variant, for the record (not a gate)."""
    lines = ["# 1D validation report", "", "L1 at t_end (cell-width weighted), per resolution.", ""]
    variants = [("default", {})]
    variants += [("conductivity_across_parts: false", {"conductivity_across_parts": False})]
    variants += [("initial_density: summation", {"summation": True})]
    for name, case in CASES.items():
        lines += [f"## {name}", "", "| variant | N | ρ | v | p | u | Fortran p |", "|---|---|---|---|---|---|---|"]
        for label, options in variants:
            if "conductivity_across_parts" in options and name not in ("02_water_water", "03_water_air"):
                continue
            results = ladder(case, work, **options)
            for n in sorted(results):
                fortran = f"{fortran_pressure_error(case, n):.4e}" if n in case.fortran else "-"
                r = results[n]
                lines.append(f"| {label} | {n} | {r['rho']:.4e} | {r['v']:.4e} | {r['p']:.4e} | {r['u']:.4e} | {fortran} |")
            ns = sorted(results)
            orders = {f: order_of_convergence(ns, [results[n][f] for n in ns]) for f in FIELDS}
            lines.append(f"| {label} | order | " + " | ".join(f"{orders[f]:.3f}" for f in FIELDS) + " | |")
        lines.append("")
    report = Path(work) / "validation_1d_report.md"
    report.write_text("\n".join(lines))
    print(f"\nreport: {report}")
