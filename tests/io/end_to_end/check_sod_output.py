"""Checks the output of examples/sod.yaml (build ticket 10 acceptance): 21 files at t = 0.01 k, each with
the 450 Particles and the selected fields, ρ within the initial states' bounds (up to overshoot)."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

out = Path(sys.argv[1])
files = json.loads((out / "sod.vtkhdf.series").read_text())["files"]
assert [f["name"] for f in files] == [f"sod_{k:06d}.vtkhdf" for k in range(21)]
assert np.allclose([f["time"] for f in files], 0.01 * np.arange(21), rtol=0, atol=1e-15)
for f in files:
    with h5py.File(out / f["name"], "r") as h:
        g = h["VTKHDF"]
        assert g["FieldData/TimeValue"][0] == f["time"]
        assert g["Points"].shape == (450, 3)
        assert set(g["PointData"].keys()) == {"global_id", "part_id", "rho", "p", "u", "v", "h"}
        rho = g["PointData/rho"][:]
        assert 0.1 < rho.min() and rho.max() < 1.1, (f["name"], rho.min(), rho.max())
print("check_sod_output: 21 files, 450 Particles each")
