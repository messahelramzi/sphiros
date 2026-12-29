"""Checks the output of examples/sedov_2d.yaml (python3 check_sedov_output.py <out dir> [ranks]):

  - the series holds the eleven snapshots t = 0, 0.025, …, 0.25, each with all 10 000 Particles (and one
    piece per rank);
  - the total energy Σ m (u + |v|²/2) stays E/4 + the cold gas's to 1e-3: nothing leaves the quarter,
    and the radial viscosity conserves energy;
  - at t = 0.25 the density peak lies within 3 % of the exact shock radius (tests/validation/sedov.py),
    and every Particle stays in the quarter.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))
from sedov import Sedov  # noqa: E402

out = Path(sys.argv[1])
ranks = int(sys.argv[2]) if len(sys.argv) > 2 else 1
files = json.loads((out / "sedov_2d.vtkhdf.series").read_text())["files"]
times = [f["time"] for f in files]
assert np.allclose(times, np.linspace(0.0, 0.25, 11), atol=1e-12), times

cold = 1.0e4 * 1.0e-4 * 2.5e-5  # the cold gas's internal energy, every Particle counted
for f in files:
    with h5py.File(out / f["name"], "r") as h:
        g = h["VTKHDF"]
        assert g["NumberOfPoints"].shape[0] == ranks, f["name"]
        pd = g["PointData"]
        m, u, v, x, rho = pd["mass"][:], pd["eint"][:], pd["v"][:], g["Points"][:], pd["rho"][:]
        assert m.size == 10000, (f["name"], m.size)
        energy = float(np.sum(m * (u + 0.5 * np.sum(v**2, axis=1))))
        assert abs(energy - (0.25 + cold)) < 1e-3 * 0.25, (f["time"], energy)
        assert np.all(x[:, :2] >= 0.0) and np.all(x[:, :2] <= 1.0), f["name"]

    if f is files[-1]:
        r = np.hypot(x[:, 0], x[:, 1])
        exact = Sedov(gamma=1.4, nu=2, rho0=1.0, energy=1.0, p0=1.0e-5).shock_radius(0.25)
        peak = r[np.argmax(rho)]
        assert abs(peak - exact) < 0.03 * exact, (peak, exact)
        print(f"sedov_2d: energy {energy:.6f}, density peak at r = {peak:.4f}, exact shock at {exact:.4f}")
