"""The restart acceptance of build ticket 13, end to end with the sphiros binary and h5py.

Usage: check_restart.py <sphiros> <mpiexec> <ranks before> <ranks after> <work dir>

Runs restart_tube.yaml three ways in <work dir>:
  whole    on <ranks before>, uninterrupted: the reference;
  stopped  on <ranks before> to max_steps, then --restart from its latest checkpoint on <ranks after>,
           into the same output prefix;
  dt_min   on <ranks before> with a dt_min the run soon meets: it must fail, naming the checkpoint it
           wrote; then --restart from that checkpoint on <ranks after> with the default dt_min.
Both must give the reference's files and series bit for bit, on any rank counts. A restart re-partitions
and re-sorts the Particles (user, 2026-12-25); in 1D the order of the neighbour sums does not change
with them (as for ticket 12's rank-count independence), so nothing differs. In 2D and 3D a restart is
expected to agree to round-off only (spec §11)."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

sphiros, mpiexec, before, after, work = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
template = (Path(__file__).parent / "restart_tube.yaml").read_text()
STOP_STEP = 20  # max_steps of the stopped run: a multiple of the checkpoint interval


def run(directory, ranks, text, restart=None, expect_failure=False):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "input.yaml").write_text(text)
    command = [mpiexec, "-n", str(ranks), sphiros, "input.yaml"]
    if restart:
        command += ["--restart", str(restart)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_PROC_BIND="false")
    result = subprocess.run(command, cwd=directory, env=env, capture_output=True, text=True, timeout=600)
    failed = result.returncode != 0
    assert failed == expect_failure, (command, result.returncode, result.stdout, result.stderr)
    return result


def edit(key_value):
    """restart_tube.yaml with one more time_integration key."""
    text = template.replace("end_time: 0.03}", f"end_time: 0.03, {key_value}}}")
    assert text != template
    return text


def series(directory):
    return [(f["name"], f["time"]) for f in json.loads((directory / "out/tube.vtkhdf.series").read_text())["files"]]


def fields(path):
    """Every point-data array and the points, ordered by global id."""
    with h5py.File(path, "r") as f:
        g = f["VTKHDF"]
        order = np.argsort(g["PointData/global_id"][:])
        out = {name: g["PointData"][name][:][order] for name in g["PointData"]}
        out["Points"] = g["Points"][:][order]
        out["TimeValue"] = g["FieldData/TimeValue"][:]
        return out


def compare(reference, candidate, label):
    assert series(candidate) == series(reference), (label, series(candidate), series(reference))
    for name, _ in series(reference):
        a, b = fields(reference / "out" / name), fields(candidate / "out" / name)
        assert a.keys() == b.keys(), (label, name)
        for key in a:
            assert np.array_equal(a[key], b[key]), (label, name, key, np.max(np.abs(a[key] - b[key])))
    print(f"{label}: {len(series(reference))} files bit for bit")


if work.exists():
    shutil.rmtree(work)
whole = work / "whole"
run(whole, before, template)

# Stopped at max_steps, restarted from its last checkpoint.
stopped = work / "stopped"
run(stopped, before, edit(f"max_steps: {STOP_STEP}"))
checkpoint = stopped / f"chk/tube_{STOP_STEP:08d}.vtkhdf"
assert checkpoint.exists(), sorted(p.name for p in (stopped / "chk").iterdir())
assert sorted(p.name for p in (stopped / "chk").iterdir()) == [f"tube_{10:08d}.vtkhdf", checkpoint.name]  # keep: 2
run(stopped, after, template, restart=checkpoint.relative_to(stopped))
compare(whole, stopped, f"max_steps stop, {before} -> {after} ranks")

# Stopped by dt_min, then restarted from the checkpoint it wrote with the default dt_min: at the first
# step (dt₀ ≈ 7.6e-4 < 1e-3) and mid-run (the CFL dt falls to about 5.4e-4 once the shock forms).
for dt_min in ("1.0e-3", "5.5e-4"):
    debug = work / f"dt_min_{dt_min}"
    result = run(debug, before, edit(f"dt_min: {dt_min}"), expect_failure=True)
    match = re.search(r"wrote the checkpoint (\S+) \(restart from it with --restart \S+\)", result.stderr)
    assert match, result.stderr
    assert "is below dt_min" in result.stderr, result.stderr
    assert (debug / match.group(1)).exists(), match.group(1)
    with h5py.File(debug / match.group(1), "r") as f:
        debug_step = f["VTKHDF/FieldData/Step"][0]
    assert (debug_step == 0) == (dt_min == "1.0e-3"), (dt_min, debug_step)
    run(debug, after, template, restart=match.group(1))
    compare(whole, debug, f"dt_min {dt_min} stop at step {debug_step}, {before} -> {after} ranks")
