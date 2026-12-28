"""Checks the output of water_thermo.yaml (build ticket 20): in every file, the temperature and void
fraction of each water Particle are the reference model's at its written (ρ, u), and both are 0 on the
gas, whose EOS knows neither. The reference model solves T by bisection, independently of the code."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))
from eos_models import WaterPhaseChange  # noqa: E402

out = Path(sys.argv[1])
files = json.loads((out / "water.vtkhdf.series").read_text())["files"]
assert len(files) == 4, [f["name"] for f in files]
water = WaterPhaseChange()
phases = set()
for f in files:
    with h5py.File(out / f["name"], "r") as h:
        g = h["VTKHDF/PointData"]
        assert set(g.keys()) == {"global_id", "part_id", "rho", "u", "p", "temperature", "void_fraction"}
        part, rho, u = g["part_id"][:], g["rho"][:], g["u"][:]
        T, alpha = g["temperature"][:], g["void_fraction"][:]
    gas = part == 2
    assert gas.sum() == 20 and np.all(T[gas] == 0) and np.all(alpha[gas] == 0), f["name"]
    for i in np.flatnonzero(~gas):
        T_ref, alpha_ref = water.state(rho[i], u[i])
        assert abs(T[i] - T_ref) <= 1e-9 * T_ref, (f["name"], i, T[i], T_ref)
        assert abs(alpha[i] - alpha_ref) <= 1e-9, (f["name"], i, alpha[i], alpha_ref)
        phases.add("liquid" if alpha_ref == 0 else "vapour" if alpha_ref == 1 else "mixture")
assert {"liquid", "mixture"} <= phases, phases
print(f"check_water_thermo: {len(files)} files, phases {sorted(phases)}")
