"""Checks the output of examples/sod.yaml: 21 files at t = 0.01 k, each with
the 450 Particles and the selected fields, ρ within the initial states' bounds (up to overshoot).
An optional second argument is the rank count: each file then has that many pieces."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np

out = Path(sys.argv[1])
ranks = int(sys.argv[2]) if len(sys.argv) > 2 else 1
files = json.loads((out / "sod.vtkhdf.series").read_text())["files"]
assert [f["name"] for f in files] == [f"sod_{k:06d}.vtkhdf" for k in range(21)]
assert np.allclose([f["time"] for f in files], 0.01 * np.arange(21), rtol=0, atol=1e-15)
for f in files:
    with h5py.File(out / f["name"], "r") as h:
        g = h["VTKHDF"]
        assert g["FieldData/TimeValue"][0] == f["time"]
        assert g["Points"].shape == (450, 3)
        pieces = g["NumberOfPoints"][:]
        assert len(pieces) == ranks and pieces.sum() == 450 and pieces.min() >= 450 // ranks, pieces
        assert sorted(g["PointData/global_id"][:]) == list(range(450))
        assert set(g["PointData"].keys()) == {"global_id", "part_id", "rank", "rho", "p", "eint", "v", "h"}
        # Piece r's rows carry rank r.
        assert np.array_equal(g["PointData/rank"][:], np.repeat(np.arange(ranks), pieces)), f["name"]
        rho = g["PointData/rho"][:]
        assert 0.1 < rho.min() and rho.max() < 1.1, (f["name"], rho.min(), rho.max())
print(f"check_sod_output: 21 files, 450 Particles each, {ranks} piece(s)")
