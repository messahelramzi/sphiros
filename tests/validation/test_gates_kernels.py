"""The kernel validation gates: every smoothing kernel on the 1D Sod shock tube (cases_kernels.py), on
its ladder:

  - every run reaches its end time;
  - the observed convergence order of ρ and p is at least ORDER_MIN, for the kernels ORDER_GATED lists;
  - no gated L1 regresses by more than 5% against baseline_kernels.json.

Set SPHIROS_UPDATE_BASELINE=1 to rewrite the baseline from this run. With SPHIROS_VALIDATION=regression
(harness.py) only the coarsest rung of each run runs, regression-gated. The report is written to
validation_kernels_report.md in the work directory.
"""

import os
from pathlib import Path

import numpy as np
import pytest

import harness
from cases_kernels import BASES, CASES, KERNELS
from harness import check_baseline, order_of_convergence, rungs, run, skip_without_ladder

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "baseline_kernels.json"
ORDER_MIN = 0.5
REGRESSION_MARGIN = 1.05
# The (case, kernel) runs whose ρ and p orders are gated: all of them.
ORDER_GATED = tuple(CASES)

_cache = {}


@pytest.fixture(scope="session")
def work(tmp_path_factory):
    path = os.environ.get("SPHIROS_VALIDATION_DIR")
    return Path(path) if path else tmp_path_factory.mktemp("validation_kernels")


def ladder(key, work):
    """{N: (state, {field: L1})} of one (case, kernel) run, once per session."""
    if key not in _cache:
        case = CASES[key]
        errors = getattr(harness, BASES[key[0]][1])
        _cache[key] = {}
        for rung in rungs(case):
            state = run(case, rung, work)
            _cache[key][case.particles(rung)] = (state, errors(case, state))
    return _cache[key]


def ids(key):
    return f"{key[0]}-{key[1]}"


@pytest.mark.parametrize("key", CASES, ids=ids)
def test_every_run_reaches_its_end_time(key, work):
    for n, (state, l1) in ladder(key, work).items():
        end = CASES[key].end_time
        assert abs(state["time"] - end) <= 1e-9 * end, f"{key}, rung {n}: stopped at t = {state['time']}"
        assert all(np.isfinite(v) for v in l1.values()), f"{key}, rung {n}: {l1}"


@pytest.mark.parametrize("field", ["rho", "p"])
@pytest.mark.parametrize("key", ORDER_GATED, ids=ids)
def test_convergence_order(key, field, work):
    skip_without_ladder()
    results = ladder(key, work)
    ns = sorted(results)
    order = order_of_convergence(ns, [results[n][1][field] for n in ns])
    assert order >= ORDER_MIN, f"{key}: observed order of {field} is {order:.3f}"


@pytest.mark.parametrize("key", CASES, ids=ids)
def test_no_regression_against_the_stored_values(key, work):
    results = {n: l1 for n, (_, l1) in ladder(key, work).items()}
    check_baseline(BASELINE, CASES[key].key, results, BASES[key[0]][2], REGRESSION_MARGIN)


def test_report(work):
    """validation_kernels_report.md: per case, each kernel's L1 at every rung and its orders."""
    lines = ["# Kernel validation", ""]
    for base, (_, _, gated) in BASES.items():
        lines += [
            f"## {base}",
            "",
            "| kernel | N | " + " | ".join(harness.FIELDS) + " |",
            "|---|---|" + "---|" * len(harness.FIELDS),
        ]
        for kernel in KERNELS:
            results = ladder((base, kernel), work)
            ns = sorted(results)
            for n in ns:
                lines.append(
                    f"| {kernel} | {n} | " + " | ".join(f"{results[n][1][f]:.4e}" for f in harness.FIELDS) + " |"
                )
            if len(ns) > 1:
                orders = [order_of_convergence(ns, [results[n][1][f] for n in ns]) for f in harness.FIELDS]
                lines.append(f"| {kernel} | order | " + " | ".join(f"{o:.2f}" for o in orders) + " |")
        lines.append("")
    (Path(work) / "validation_kernels_report.md").write_text("\n".join(lines))
