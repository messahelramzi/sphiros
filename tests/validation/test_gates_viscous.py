"""The viscous validation gates, on each case's ladder of linear resolutions, gated like
sod_2d (test_gates_2d.py):

  - the observed convergence order of the velocity L1, against the linear resolution, is at least 0.5
    with number_density;
  - no velocity L1 regresses by more than 5% against baseline_viscous.json, in any discretisation;
  - mass and volume run too: their orders are reported.

The cases are in cases_viscous.py. Set SPHIROS_UPDATE_BASELINE=1 to rewrite the baseline from this run.
With SPHIROS_VALIDATION=regression (harness.py) only the coarsest rung of each run runs, regression-gated.
The report is written to validation_viscous_report.md in the work directory.
"""

import os
from pathlib import Path

import pytest

from cases_viscous import CASES, velocity_error
from harness import check_baseline, order_of_convergence, rungs, run, skip_without_ladder

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "baseline_viscous.json"
ORDER_MIN = 0.5
REGRESSION_MARGIN = 1.05

_cache = {}

RUNS = [(name, d) for name, case in CASES.items() for d in case.discretisations]


def label(name, discretisation):
    """The run's baseline key and report heading; number_density keeps the bare case name."""
    return name if discretisation == "number_density" else f"{name} {discretisation}"


def ladder(case, work, discretisation="number_density"):
    """{n: (state, errors)} over the case's ladder, run once per session."""
    key = label(case.name, discretisation)
    options = {} if discretisation == "number_density" else {"discretisation": discretisation}
    if key not in _cache:
        _cache[key] = {}
        for n in rungs(case):
            state = run(case, n, work, **options)
            _cache[key][n] = (state, velocity_error(case, state))
    return _cache[key]


@pytest.fixture(scope="session")
def work(tmp_path_factory):
    path = os.environ.get("SPHIROS_VALIDATION_DIR")
    return Path(path) if path else tmp_path_factory.mktemp("validation_viscous")


@pytest.mark.parametrize("name, discretisation", [r for r in RUNS if r[1] in CASES[r[0]].order_gated])
def test_convergence_order(name, discretisation, work):
    skip_without_ladder()
    results = ladder(CASES[name], work, discretisation)
    ns = sorted(results)
    order = order_of_convergence(ns, [results[n][1]["v"] for n in ns])
    assert order >= ORDER_MIN, f"{label(name, discretisation)}: observed order of v is {order:.3f}"


@pytest.mark.parametrize("name, discretisation", RUNS)
def test_no_regression_against_the_stored_values(name, discretisation, work):
    case = CASES[name]
    check_baseline(
        BASELINE,
        label(name, discretisation),
        {n: errs for n, (_, errs) in ladder(case, work, discretisation).items()},
        case.gated,
        REGRESSION_MARGIN,
    )


def test_report(work):
    """Writes the velocity L1 table of every case, for the record (not a gate)."""
    lines = [
        "# Viscous validation report",
        "",
        "Velocity L1 |v − v_exact| at t_end (SPH-volume weighted), its maximum, and the density L1 against "
        "ρ₀, per linear resolution n.",
        "",
    ]
    for name, discretisation in RUNS:
        case = CASES[name]
        results = ladder(case, work, discretisation)
        lines += [
            f"## {label(name, discretisation)}",
            "",
            "| n | Particles | v L1 | v max | ρ − ρ₀ L1 |",
            "|---|---|---|---|---|",
        ]
        for n in sorted(results):
            _, r = results[n]
            lines.append(f"| {n} | {case.particles(n)} | {r['v']:.4e} | {r['v_max']:.4e} | {r['rho']:.4e} |")
        ns = sorted(results)
        if len(ns) > 1:
            lines += [f"| order | | {order_of_convergence(ns, [results[n][1]['v'] for n in ns]):.3f} | | |"]
        lines += [""]
    report = Path(work) / "validation_viscous_report.md"
    report.write_text("\n".join(lines))
    print(f"\nreport: {report}")
