"""Runs SPHIROS on a validation case and measures it against the exact solution (14).

In 1D, L1 errors are cell-width weighted: each Particle stands for the interval between the midpoints
to its neighbours (the end cells reach the walls), so
    L1(f) = Σ_i w_i |f_i − f_exact(x_i)| / (b − a).
In 2D the weight is each Particle's SPH volume V_i = m_i / ρ_i:
    L1(f) = Σ_i V_i |f_i − f_exact(x_i)| / Σ_i V_i.

A case gives `particles(r)` and `yaml(r, prefix)` for each rung r of its ladder (the 1D cases also take
the report variants' options).

SPHIROS_VALIDATION=regression (CMake's SPHIROS_VALIDATION, CI's setting) makes the suites a
non-regression check: each gated run runs only the coarsest rung of its ladder, gated against its
stored values; the order gates, which need the ladder, are skipped, and the reports cover only the
gated runs. Unset or `full`: the whole ladders, every gate.
"""
import json
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np


HERE = Path(__file__).resolve().parent
FIELDS = ("rho", "v", "p", "u")


REGRESSION_ONLY = os.environ.get("SPHIROS_VALIDATION", "full") == "regression"


def rungs(case):
    """The rungs to run: the whole ladder, or its coarsest rung alone in regression mode."""
    return tuple(case.ladder[:1]) if REGRESSION_ONLY else tuple(case.ladder)


def skip_without_ladder():
    """Skips an order gate in regression mode: one rung has no order."""
    import pytest
    if REGRESSION_ONLY:
        pytest.skip("SPHIROS_VALIDATION=regression: the coarsest rung only, no order")


def cell_widths(x, lo, hi):
    mid = 0.5 * (x[1:] + x[:-1])
    edges = np.concatenate([[lo], mid, [hi]])
    return np.diff(edges)


def l1(x, f, exact, lo, hi):
    order = np.argsort(x)
    x, f, exact = x[order], f[order], exact[order]
    return float(np.sum(cell_widths(x, lo, hi) * np.abs(f - exact)) / (hi - lo))


def run(case, refinement, work, **options):
    """Runs one rung (cached: a finished run with the same input is not repeated) and returns the
    final state, sorted by global id: x and v (first components), points and vel (N × 3), rho, p, u,
    mass when written, and the time."""
    tag = "_".join([case.name, str(case.particles(refinement))] +
                   [f"{k}-{v}" for k, v in sorted(options.items())])
    directory = Path(work) / tag
    directory.mkdir(parents=True, exist_ok=True)
    text = case.yaml(refinement, "out/run", **options)
    series = directory / "out" / "run.vtkhdf.series"
    exe = Path(os.environ["SPHIROS_EXE"])
    # A run is reused only if it finished with this input and this binary (size and mtime).
    record = {"input": text, "exe": str(exe.resolve()), "size": exe.stat().st_size, "mtime_ns": exe.stat().st_mtime_ns}
    done = directory / "done.json"
    if not (series.exists() and done.exists() and json.loads(done.read_text()) == record):
        done.unlink(missing_ok=True)
        if (directory / "out").exists():
            for old in (directory / "out").iterdir():
                old.unlink()
        (directory / "input.yaml").write_text(text)
        if hasattr(case, "prepare"):  # a case whose input names a file it writes (taylor_green's Particles)
            case.prepare(refinement, directory)
        env = dict(os.environ, OMP_PROC_BIND="false")
        result = subprocess.run([str(exe), "input.yaml"], cwd=directory, env=env, capture_output=True, text=True)
        (directory / "run.log").write_text(result.stdout + result.stderr)
        if result.returncode != 0:
            raise RuntimeError(f"{tag}: sphiros failed:\n{result.stdout}\n{result.stderr}")
        done.write_text(json.dumps(record))
    files = json.loads(series.read_text())["files"]
    with h5py.File(directory / "out" / files[-1]["name"], "r") as f:
        g = f["VTKHDF"]
        order = np.argsort(g["PointData/global_id"][:])
        state = {"points": g["Points"][:][order], "time": float(g["FieldData/TimeValue"][0])}
        # The output's arrays under the harness's names: the internal energy eint is its u.
        for name, array in (("rho", "rho"), ("p", "p"), ("u", "eint"), ("mass", "mass")):
            if array in g["PointData"]:
                state[name] = g["PointData"][array][:][order]
        state["vel"] = g["PointData/v"][:][order]
    state["x"], state["v"] = state["points"][:, 0], state["vel"][:, 0]
    return state


def errors(case, state):
    """L1 of ρ, v, p, u against the exact solution at the state's time, over the case's window (the
    Particles inside it) where it has one, else over its domain."""
    lo, hi = case.window or case.domain
    inside = (state["x"] >= lo) & (state["x"] <= hi)
    x = state["x"][inside]
    exact = dict(zip(FIELDS, case.exact(state["time"], x)))
    return {k: l1(x, state[k][inside], exact[k], lo, hi) for k in FIELDS}


def errors_2d(case, state):
    """L1 of ρ, v, p, u against the case's exact solution, weighted by the SPH volume m / ρ."""
    exact, ours = case.exact(state), case.numerical(state)
    volume = state["mass"] / state["rho"]
    return {k: float(np.sum(volume * np.abs(ours[k] - exact[k])) / np.sum(volume)) for k in FIELDS}


def check_baseline(path, name, results, fields, margin):
    """The regression gate: every L1 in results ({rung: {field: L1}}) is at most margin × its stored
    value in the JSON file at path; every rung run must be stored. With SPHIROS_UPDATE_BASELINE set,
    stores them instead and skips (in regression mode, only the rungs run are replaced)."""
    import pytest  # here, so the documentation can import the harness without pytest
    results = {str(n): v for n, v in results.items()}
    if os.environ.get("SPHIROS_UPDATE_BASELINE"):
        stored = json.loads(path.read_text()) if path.exists() else {}
        stored[name] = {**stored.get(name, {}), **results} if REGRESSION_ONLY else results
        path.write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n")
        pytest.skip("baseline updated")
    stored = json.loads(path.read_text())[name]
    missing = sorted(set(results) - set(stored))
    assert not missing, f"{name}: no stored values for rungs {missing} (SPHIROS_UPDATE_BASELINE=1 stores them)"
    for n, values in results.items():
        for field in fields:
            assert values[field] <= margin * stored[n][field], (
                f"{name} N={n}: {field} L1 {values[field]:.4e} regressed past {margin} × {stored[n][field]:.4e}")


def order_of_convergence(ns, l1s):
    """The least-squares slope of −log L1 against log N."""
    return float(-np.polyfit(np.log(ns), np.log(l1s), 1)[0])
