"""The 1D validation gates, on each case's resolution ladder:

  - the observed convergence order of ρ and p is at least 0.5;
  - no L1 of ρ, v, p, eint regresses by more than 5% against baseline_1d.json.

The default settings are gated, with each of the three discretisations: their
baselines are stored under the case's name, and "<name> mass", "<name> volume". Every gated run starts
with the initial density smoothing (initial_density: {method: summation, shepard: true}, user
2026-12-27; without it case 03 with volume converges at order 0.40 in ρ, its L1 stalling at the
contact). Cases 02 and 03 also run with conductivity_across_parts false, and cases 01–03 and sod
without the smoothing; those runs are reported (validation_1d_report.md in the work directory), not
gated. Cases 04–06
run only their gated ladders: case 04's fixed dt makes each ladder a few minutes. Set
SPHIROS_UPDATE_BASELINE=1 to rewrite the baseline from this run. With SPHIROS_VALIDATION=regression
(harness.py) only the coarsest rung of each gated run runs, regression-gated, and the report has only
the gated runs.
"""

import os
from pathlib import Path

import pytest

from cases_1d import CASES
from harness import (
    FIELDS,
    REGRESSION_ONLY,
    check_baseline,
    errors,
    order_of_convergence,
    rungs,
    run,
    skip_without_ladder,
)

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "baseline_1d.json"
ORDER_MIN = 0.5
REGRESSION_MARGIN = 1.05

DISCRETISATIONS = ("number_density", "mass", "volume")

_cache = {}


# The cases that also run the report's variants beyond the discretisations.
REPORT_VARIANTS_FOR = ("01_air_air", "02_water_water", "03_water_air", "sod")


def with_discretisation(discretisation):
    """The run options for a discretisation; number_density is the default, so it adds none."""
    return {} if discretisation == "number_density" else {"discretisation": discretisation}


def gated_options(name, discretisation):
    """The options of the gated run of a case with a discretisation (the smoothing is the cases' default)."""
    return with_discretisation(discretisation)


def baseline_key(name, discretisation):
    """The run's key in baseline_1d.json; number_density keeps the bare case name."""
    return name if discretisation == "number_density" else f"{name} {discretisation}"


def ladder(case, work, **options):
    """{N: {field: L1}} over the case's ladder, run once per session."""
    key = (case.name, tuple(sorted(options.items())))
    if key not in _cache:
        _cache[key] = {case.particles(r): errors(case, run(case, r, work, **options)) for r in rungs(case)}
    return _cache[key]


@pytest.fixture(scope="session")
def work(tmp_path_factory):
    path = os.environ.get("SPHIROS_VALIDATION_DIR")
    return Path(path) if path else tmp_path_factory.mktemp("validation_1d")


@pytest.mark.parametrize("discretisation", DISCRETISATIONS)
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("field", ["rho", "p"])
def test_convergence_order(name, field, discretisation, work):
    skip_without_ladder()
    results = ladder(CASES[name], work, **gated_options(name, discretisation))
    ns = sorted(results)
    order = order_of_convergence(ns, [results[n][field] for n in ns])
    assert order >= ORDER_MIN, f"{name}, {discretisation}: observed order of {field} is {order:.3f}"


@pytest.mark.parametrize("discretisation", DISCRETISATIONS)
@pytest.mark.parametrize("name", CASES)
def test_no_regression_against_the_stored_values(name, discretisation, work):
    check_baseline(
        BASELINE,
        baseline_key(name, discretisation),
        ladder(CASES[name], work, **gated_options(name, discretisation)),
        FIELDS,
        REGRESSION_MARGIN,
    )


def test_report(work):
    """Writes the L1 table of every case and variant, for the record (not a gate)."""
    lines = ["# 1D validation report", "", "L1 at t_end (cell-width weighted), per resolution.", ""]
    variants = [("default", {})]
    variants += [(f"discretisation: {d}", with_discretisation(d)) for d in DISCRETISATIONS[1:]]
    if not REGRESSION_ONLY:  # the ungated variants
        variants += [
            ("discretisation: volume, initial_density: none", {"discretisation": "volume", "summation": False})
        ]
        variants += [("conductivity_across_parts: false", {"conductivity_across_parts": False})]
        variants += [("initial_density: none", {"summation": False})]
    for name, case in CASES.items():
        lines += [f"## {name}", "", "| variant | N | ρ | v | p | eint |", "|---|---|---|---|---|---|"]
        for label, options in variants:
            if "conductivity_across_parts" in options and name not in ("02_water_water", "03_water_air"):
                continue
            if name not in REPORT_VARIANTS_FOR and set(options) - {"discretisation"}:
                continue
            results = ladder(case, work, **options)
            for n in sorted(results):
                r = results[n]
                lines.append(f"| {label} | {n} | {r['rho']:.4e} | {r['v']:.4e} | {r['p']:.4e} | {r['eint']:.4e} |")
            ns = sorted(results)
            if len(ns) < 2:
                continue
            orders = {f: order_of_convergence(ns, [results[n][f] for n in ns]) for f in FIELDS}
            lines.append(f"| {label} | order | " + " | ".join(f"{orders[f]:.3f}" for f in FIELDS) + " |")
        lines.append("")
    report = Path(work) / "validation_1d_report.md"
    report.write_text("\n".join(lines))
    print(f"\nreport: {report}")
