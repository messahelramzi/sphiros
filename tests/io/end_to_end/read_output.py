"""Reads the output of small_tube.yaml back with h5py: the .series index;
in every file the sizes, the per-piece cells, the global ids, and fields that must agree at one tⁿ
(p from the EOS and h from ρ, each computed at the same evaluation); and the t = 0 file against the
input lattice."""

import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

out = Path(sys.argv[1])
series = json.loads((out / "tube.vtkhdf.series").read_text())
names = [f["name"] for f in series["files"]]
times = [f["time"] for f in series["files"]]
assert names == [f"tube_{k:06d}.vtkhdf" for k in range(4)], names
assert times == [0.0, 0.01, 0.02, 0.03], times

n = 30  # 20 Particles at spacing 0.025 on [0, 0.5], 10 at 0.05 on [0.5, 1]
for name, t in zip(names, times):
    with h5py.File(out / name, "r") as f:
        g = f["VTKHDF"]
        assert g.attrs["Type"].decode() == "UnstructuredGrid"
        assert g.attrs["Units"].decode() == "SI"
        assert list(g["NumberOfPoints"][:]) == [n]
        assert g["FieldData/TimeValue"][0] == t
        assert g["Points"].shape == (n, 3), g["Points"].shape
        for field, shape in {
            "rho": (n,),
            "p": (n,),
            "eint": (n,),
            "h": (n,),
            "v": (n, 3),
            "global_id": (n,),
            "part_id": (n,),
            "rank": (n,),
        }.items():
            assert g["PointData"][field].shape == shape, (name, field, g["PointData"][field].shape)
        assert np.all(g["Types"][:] == 1)
        assert list(g["NumberOfCells"][:]) == [n] and list(g["NumberOfConnectivityIds"][:]) == [n]
        assert np.array_equal(g["Offsets"][:], np.arange(n + 1))
        assert np.array_equal(g["Connectivity"][:], np.arange(n))
        assert np.array_equal(np.sort(g["PointData/global_id"][:]), np.arange(n))
        assert np.all(g["PointData/rank"][:] == 0)  # one piece, written by rank 0
        pd = g["PointData"]
        rho, u, p, h, part = (pd[k][:] for k in ("rho", "eint", "p", "h", "part_id"))
        mass = np.where(part == 0, 0.025, 0.125 * 0.05)  # constant per Part: rho * spacing
        assert np.all(np.isfinite(g["Points"][:])) and np.all(np.isfinite(pd["v"][:]))
        assert np.allclose(p, 0.4 * rho * u, rtol=1e-12), (name, p - 0.4 * rho * u)  # ideal gas, gamma 1.4
        assert np.allclose(h, 1.2 * mass / rho, rtol=1e-12), name  # h = eta (m / rho)^(1/D), D = 1

with h5py.File(out / names[0], "r") as f:
    g = f["VTKHDF"]
    order = np.argsort(g["PointData/global_id"][:])  # compare by global id, never by array order
    x = g["Points"][:][order]
    rho, u, p = (g["PointData"][k][:][order] for k in ("rho", "eint", "p"))
    v, part = g["PointData/v"][:][order], g["PointData/part_id"][:][order]
    left = part == 0
    assert left.sum() == 20 and (~left).sum() == 10
    assert np.allclose(x[:, 1:], 0.0) and np.allclose(v, 0.0)
    assert np.allclose(rho, np.where(left, 1.0, 0.125)), rho
    assert np.allclose(u, np.where(left, 2.5, 2.0)), u
    assert np.allclose(p, np.where(left, 1.0, 0.1)), p
    lattice = np.concatenate([0.0125 + 0.025 * np.arange(20), 0.525 + 0.05 * np.arange(10)])
    assert np.allclose(np.sort(x[:, 0]), lattice), (np.sort(x[:, 0]), lattice)
print(f"read_output: {len(names)} files, {n} Particles each, t = 0 file matches the input")
