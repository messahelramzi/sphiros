"""The restart acceptance, end to end with the sphiros binary and h5py.

Usage: check_restart.py <sphiros> <mpiexec> <ranks before> <ranks after> <work dir> [<case>]

SPHIROS_MPIEXEC_PREFLAGS, if set, holds mpiexec flags put before the program (CMake's MPIEXEC_PREFLAGS,
for example --oversubscribe on a CI runner with fewer cores than ranks).

<case> is one of CASES (default restart_tube.yaml, 1D; restart_sod_2d.yaml, restart_sod_3d.yaml). It runs
three ways in <work dir>:
  whole    on <ranks before>, uninterrupted: the reference;
  stopped  on <ranks before> to max_steps, then --restart from its latest checkpoint on <ranks after>,
           into the same output prefix;
  dt_min   on <ranks before> with a dt_min the run soon meets: it must fail, naming the checkpoint it
           wrote; then --restart from that checkpoint on <ranks after> with the default dt_min.
Both must give the reference's files and series. In 1D, bit for bit on any rank counts: a restart
re-partitions and re-sorts the Particles, but in 1D the order of the neighbour sums
does not change with them (as for the rank-count independence of a run). In 2D and 3D:
bit for bit on the same rank count; on another, within a relative ROUND_OFF of each array's largest
magnitude (and the series times within ROUND_OFF), since the pair sums change order with the partition.
Measured: at most 6e-16 in 2D, 4e-15 in 3D, as much as an uninterrupted run on another rank count; any
restart fault (a field lost, a stale half step) shows at 1e-6 or more. The runs are short, so the
round-off cannot grow."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

ROUND_OFF = 1e-12


class Case(NamedTuple):
    name: str  # the output and checkpoint prefix name
    dt_min_at_start: str  # above dt₀: the run stops at step 0
    dt_min_mid_run: str  # the CFL dt falls below it at mid_run_step
    mid_run_step: int
    bitwise_across_ranks: bool  # 1D: bit for bit on any rank counts


CASES = {
    # dt₀ ≈ 7.6e-4; the CFL dt falls to about 5.4e-4 once the shock forms.
    "restart_tube.yaml": Case("tube", "1.0e-3", "5.5e-4", 30, True),
    # dt₀ ≈ 3.0e-3; the CFL dt falls to about 1.42e-3 by step 9.
    "restart_sod_2d.yaml": Case("sod", "1.0e-2", "1.43e-3", 9, False),
    # dt₀ ≈ 3.8e-3; the CFL dt falls to about 1.70e-3 by step 9.
    "restart_sod_3d.yaml": Case("sod", "1.0e-2", "1.71e-3", 9, False),
}

sphiros, mpiexec, before, after, work = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
case_file = sys.argv[6] if len(sys.argv) > 6 else "restart_tube.yaml"
case = CASES[case_file]
template = (Path(__file__).parent / case_file).read_text()
NAME = case.name
BITWISE = case.bitwise_across_ranks or before == after
STOP_STEP = 20  # max_steps of the stopped run: a multiple of the checkpoint interval


def run(directory, ranks, text, restart=None, expect_failure=False):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "input.yaml").write_text(text)
    command = [
        mpiexec,
        "-n",
        str(ranks),
        *os.environ.get("SPHIROS_MPIEXEC_PREFLAGS", "").split(),
        sphiros,
        "input.yaml",
    ]
    if restart:
        command += ["--restart", str(restart)]
    threads = os.environ.get("SPHIROS_TEST_THREADS", "1")  # per rank (tests/io/CMakeLists.txt)
    env = dict(os.environ, OMP_NUM_THREADS=threads, OMP_PROC_BIND="false")
    result = subprocess.run(command, cwd=directory, env=env, capture_output=True, text=True, timeout=600)
    failed = result.returncode != 0
    assert failed == expect_failure, (command, result.returncode, result.stdout, result.stderr)
    return result


def edit(key_value):
    """The case with one more time_integration key."""
    text = re.sub(r"(end_time: [0-9.eE+-]+)\}", rf"\1, {key_value}}}", template, count=1)
    assert text != template
    return text


def series(directory):
    return [(f["name"], f["time"]) for f in json.loads((directory / f"out/{NAME}.vtkhdf.series").read_text())["files"]]


def fields(path):
    """Every point-data array and the points, ordered by global id."""
    with h5py.File(path, "r") as f:
        g = f["VTKHDF"]
        order = np.argsort(g["PointData/global_id"][:])
        out = {name: g["PointData"][name][:][order] for name in g["PointData"]}
        out["Points"] = g["Points"][:][order]
        out["TimeValue"] = g["FieldData/TimeValue"][:]
        return out


def same(a, b):
    """Bit for bit, or (another rank count in 2D and 3D) within ROUND_OFF of the larger magnitude."""
    if BITWISE:
        return np.array_equal(a, b)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return False
    scale = max(float(np.max(np.abs(a), initial=0.0)), float(np.max(np.abs(b), initial=0.0)))
    return float(np.max(np.abs(a - b), initial=0.0)) <= ROUND_OFF * scale


def compare(reference, candidate, label):
    ref, cand = series(reference), series(candidate)
    assert [n for n, _ in cand] == [n for n, _ in ref], (label, cand, ref)
    assert same([t for _, t in cand], [t for _, t in ref]), (label, cand, ref)
    for name, _ in ref:
        a, b = fields(reference / "out" / name), fields(candidate / "out" / name)
        assert a.keys() == b.keys(), (label, name)
        for key in a:
            if key == "rank" and before != after:
                continue  # the decomposition, not the state: it changes with the rank count
            assert same(a[key], b[key]), (label, name, key, np.max(np.abs(a[key] - b[key])))
    print(f"{label}: {len(ref)} files " + ("bit for bit" if BITWISE else f"within {ROUND_OFF:g}"))


if work.exists():
    shutil.rmtree(work)
whole = work / "whole"
run(whole, before, template)

# Stopped at max_steps, restarted from its last checkpoint.
stopped = work / "stopped"
run(stopped, before, edit(f"max_steps: {STOP_STEP}"))
checkpoint = stopped / f"chk/{NAME}_{STOP_STEP:08d}.vtkhdf"
assert checkpoint.exists(), sorted(p.name for p in (stopped / "chk").iterdir())
assert sorted(p.name for p in (stopped / "chk").iterdir()) == [f"{NAME}_{10:08d}.vtkhdf", checkpoint.name]  # keep: 2
run(stopped, after, template, restart=checkpoint.relative_to(stopped))
compare(whole, stopped, f"max_steps stop, {before} -> {after} ranks")

# Stopped by dt_min, then restarted from the checkpoint it wrote with the default dt_min: at the first
# step and mid-run (CASES).
for dt_min, stop_step in ((case.dt_min_at_start, 0), (case.dt_min_mid_run, case.mid_run_step)):
    debug = work / f"dt_min_{dt_min}"
    result = run(debug, before, edit(f"dt_min: {dt_min}"), expect_failure=True)
    match = re.search(r"wrote the checkpoint (\S+) \(restart from it with --restart \S+\)", result.stderr)
    assert match, result.stderr
    assert "is below dt_min" in result.stderr, result.stderr
    assert (debug / match.group(1)).exists(), match.group(1)
    with h5py.File(debug / match.group(1), "r") as f:
        debug_step = f["VTKHDF/FieldData/Step"][0]
    assert debug_step == stop_step, (dt_min, debug_step, stop_step)
    run(debug, after, template, restart=match.group(1))
    compare(whole, debug, f"dt_min {dt_min} stop at step {debug_step}, {before} -> {after} ranks")
