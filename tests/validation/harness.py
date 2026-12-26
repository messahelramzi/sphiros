"""Runs SPHiros on a validation case and measures it against the exact solution (build tickets 11, 14).

In 1D, L1 errors are cell-width weighted: each Particle stands for the interval between the midpoints
to its neighbours (the end cells reach the walls), so
    L1(f) = Σ_i w_i |f_i − f_exact(x_i)| / (b − a).
The same norm is applied to the Fortran's archived profiles, so the two are compared like for like.
In 2D the weight is each Particle's SPH volume V_i = m_i / ρ_i:
    L1(f) = Σ_i V_i |f_i − f_exact(x_i)| / Σ_i V_i.

A case gives `particles(r)` and `yaml(r, prefix)` for each rung r of its ladder (the 1D cases also take
the report variants' options).
"""
import json
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np

from riemann import sample

HERE = Path(__file__).resolve().parent
FIELDS = ("rho", "v", "p", "u")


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
        for name in ("rho", "p", "u", "mass"):
            if name in g["PointData"]:
                state[name] = g["PointData"][name][:][order]
        state["vel"] = g["PointData/v"][:][order]
    state["x"], state["v"] = state["points"][:, 0], state["vel"][:, 0]
    return state


def errors(case, state):
    """L1 of ρ, v, p, u against the exact solution at the state's time."""
    left, right = case.exact_states()
    exact = dict(zip(FIELDS, sample(left, right, case.interface, state["time"], state["x"])))
    lo, hi = case.domain
    return {k: l1(state["x"], state[k], exact[k], lo, hi) for k in FIELDS}


def errors_2d(case, state):
    """L1 of ρ, v, p, u against the case's exact solution, weighted by the SPH volume m / ρ."""
    exact, ours = case.exact(state), case.numerical(state)
    volume = state["mass"] / state["rho"]
    return {k: float(np.sum(volume * np.abs(ours[k] - exact[k])) / np.sum(volume)) for k in FIELDS}


def fortran_pressure_error(case, n):
    """Pressure L1 of the Fortran's archived profile at n Particles, at the time of that file."""
    path, time = case.fortran[n]
    data = np.loadtxt(HERE / path, skiprows=1)
    left, right = case.exact_states()
    exact = sample(left, right, case.interface, time, data[:, 0])[2]
    lo, hi = case.domain
    return l1(data[:, 0], data[:, 1], exact, lo, hi)


def check_baseline(path, name, results, fields, margin):
    """The regression gate: every L1 in results ({rung: {field: L1}}) is at most margin × its stored
    value in the JSON file at path. With SPHIROS_UPDATE_BASELINE set, stores them instead and skips."""
    import pytest  # here, so the documentation can import the harness without pytest
    results = {str(n): v for n, v in results.items()}
    if os.environ.get("SPHIROS_UPDATE_BASELINE"):
        stored = json.loads(path.read_text()) if path.exists() else {}
        stored[name] = results
        path.write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n")
        pytest.skip("baseline updated")
    for n, values in json.loads(path.read_text())[name].items():
        for field in fields:
            assert results[n][field] <= margin * values[field], (
                f"{name} N={n}: {field} L1 {results[n][field]:.4e} regressed past {margin} × {values[field]:.4e}")


def order_of_convergence(ns, l1s):
    """The least-squares slope of −log L1 against log N."""
    return float(-np.polyfit(np.log(ns), np.log(l1s), 1)[0])
