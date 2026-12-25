"""The 2D validation gates (spec §12, build ticket 14), on each case's ladder of linear resolutions:

  - the observed convergence order of ρ and p, against the linear resolution, is at least 0.5;
  - planar Sod stays planar: |v_y| stays at round-off, ≤ 1e-8 max |v_x|, up to n = 400 (a mirror-corner
    fault would show at once), and ≤ 1e-2 max |v_x| at every rung. With the radial viscosity, which does
    not damp shear, round-off grows at the contact with resolution: 1e-13 at n = 200, 9e-11 at 400,
    6e-3 at 800, mid-strip (spec §12). The 1e-2 bound leaves a factor 1.7: another compiler or thread
    count may land elsewhere, since the growth amplifies round-off;
  - no gated L1 regresses by more than 5% against baseline_2d.json (Sedov's u is +∞ at the exact
    centre, so it is reported, not gated).

Set SPHIROS_UPDATE_BASELINE=1 to rewrite the baseline from this run. The report is written to
validation_2d_report.md in the work directory.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from cases_2d import CASES
from harness import FIELDS, check_baseline, errors_2d, order_of_convergence, run

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "baseline_2d.json"
ORDER_MIN = 0.5
REGRESSION_MARGIN = 1.05
ROUND_OFF, ROUND_OFF_UP_TO, PLANAR = 1e-8, 400, 1e-2

_cache = {}


def ladder(case, work):
    """{n: (state, {field: L1})} over the case's ladder, run once per session."""
    if case.name not in _cache:
        _cache[case.name] = {}
        for n in case.ladder:
            state = run(case, n, work)
            _cache[case.name][n] = (state, errors_2d(case, state))
    return _cache[case.name]


@pytest.fixture(scope="session")
def work(tmp_path_factory):
    path = os.environ.get("SPHIROS_VALIDATION_DIR")
    return Path(path) if path else tmp_path_factory.mktemp("validation_2d")


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("field", ["rho", "p"])
def test_convergence_order(name, field, work):
    results = ladder(CASES[name], work)
    ns = sorted(results)
    order = order_of_convergence(ns, [results[n][1][field] for n in ns])
    assert order >= ORDER_MIN, f"{name}: observed order of {field} is {order:.3f}"


@pytest.mark.parametrize("name", [n for n in CASES if CASES[n].planar])
def test_planar_flow_stays_planar(name, work):
    for n, (state, _) in ladder(CASES[name], work).items():
        vx, vy = state["vel"][:, 0], state["vel"][:, 1]
        bound = (ROUND_OFF if n <= ROUND_OFF_UP_TO else PLANAR) * np.max(np.abs(vx))
        assert np.max(np.abs(vy)) <= bound, f"n={n}: max |v_y| {np.max(np.abs(vy)):.3e} > {bound:.1e}"


@pytest.mark.parametrize("name", CASES)
def test_no_regression_against_the_stored_values(name, work):
    case = CASES[name]
    check_baseline(BASELINE, name, {n: errs for n, (_, errs) in ladder(case, work).items()}, case.gated, REGRESSION_MARGIN)


def test_report(work):
    """Writes the L1 table of both cases, for the record (not a gate)."""
    lines = ["# 2D validation report", "", "L1 at t_end (SPH-volume weighted), per linear resolution n.", ""]
    for name, case in CASES.items():
        results = ladder(case, work)
        lines += [f"## {name}", "", "| n | Particles | ρ | v | p | u | max abs v_y / max abs v_x |", "|---|---|---|---|---|---|---|"]
        for n in sorted(results):
            state, r = results[n]
            planar = np.max(np.abs(state["vel"][:, 1])) / np.max(np.abs(state["vel"][:, 0]))
            lines.append(f"| {n} | {case.particles(n)} | {r['rho']:.4e} | {r['v']:.4e} | {r['p']:.4e} | {r['u']:.4e} | "
                         + (f"{planar:.1e} |" if case.planar else "- |"))
        ns = sorted(results)
        orders = {f: order_of_convergence(ns, [results[n][1][f] for n in ns]) for f in FIELDS}
        lines += ["| order | | " + " | ".join(f"{orders[f]:.3f}" for f in FIELDS) + " | |", ""]
    report = Path(work) / "validation_2d_report.md"
    report.write_text("\n".join(lines))
    print(f"\nreport: {report}")
