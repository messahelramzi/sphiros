"""Initial Particles of the 2D shock-bubble cases r22.yaml and helium.yaml: a Mach 1.22 shock in air hits
a cylindrical gas bubble (Haas & Sturtevant 1987; set-up of Quirk & Karni 1996).

    python3 shock_bubble.py r22.yaml            # default resolution
    python3 shock_bubble.py helium.yaml --ny 100

--ny is the number of Particles over the half height, 44.5 mm: the spacing is 44.5 mm / ny and the total
about 20 ny^2 Particles. The script writes the file that particles.file.path names, and the two `mass:`
values of the YAML, the only ones that depend on the resolution. Nothing else in the YAML changes.

Half domain, y >= 0 (SI units, bubble centre at the origin, the shock travels towards -x):

    x = X_LEFT          bubble, R = 25 mm          X_SHOCK                  X_RIGHT
      |   air at rest      ( )    air at rest         |  shocked air, u < 0   |

The input has no inflow boundary: the shocked air leaves the wall at X_RIGHT, which sends a rarefaction
after it. X_RIGHT is far enough for it not to reach the bubble before t = 1 ms.

Needs numpy, h5py and PyYAML.
"""

import argparse
import re
from pathlib import Path

import h5py
import numpy as np
import yaml

HEIGHT = 0.0445  # half the shock tube's 89 mm
RADIUS = 0.025
MACH = 1.22
RHO_AIR, P0 = 1.225, 101325.0
R_AIR = 0.287  # gas constants, kJ/(kg K): Quirk & Karni, table 1
R_BUBBLE = {"r22": 0.091, "helium": 1.578}  # helium: with 28 % of air by mass, as in the experiment

# Lengths are whole numbers of HEIGHT (of compressed HEIGHT behind the shock), so that every ny fills them
# with whole columns and the walls in the YAML stay put.
N_LEFT, N_AHEAD, N_BEHIND = 7, 1, 12


def lattice(x0, nx, dx, ny, dy):
    """Cell centres of nx columns from x0 and ny rows from y = 0."""
    x, y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy, indexing="ij")
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(nx * ny)])


def write_vtkhdf(path, points, data):
    """One VTKHDF UnstructuredGrid piece of vertex cells."""
    n = len(points)
    with h5py.File(path, "w") as f:
        g = f.create_group("VTKHDF")
        g.attrs["Version"] = np.array([2, 0])
        g.attrs["Type"] = np.bytes_("UnstructuredGrid")
        for name in ("NumberOfPoints", "NumberOfCells", "NumberOfConnectivityIds"):
            g[name] = np.array([n])
        g["Points"] = points
        g["Connectivity"] = np.arange(n)
        g["Offsets"] = np.arange(n + 1)
        g["Types"] = np.ones(n, dtype=np.uint8)  # VTK_VERTEX
        for name, values in data.items():
            g[f"PointData/{name}"] = values


def main():
    parser = argparse.ArgumentParser(description="Initial Particles of the 2D shock-bubble cases.")
    parser.add_argument("input", type=Path, help="r22.yaml or helium.yaml")
    parser.add_argument("--ny", type=int, default=50, help="Particles over the half height (default 50)")
    args = parser.parse_args()
    if args.ny < 4:
        parser.error("--ny must be at least 4")

    text = args.input.read_text()
    case = yaml.safe_load(text)
    gamma = {e["name"]: e["gamma"] for e in case["eos"]}
    source = case["particles"]["file"]
    air, bubble = (source["part_map"][k]["part"] for k in (0, 1))  # file Part ids: 0 air, 1 bubble

    # Air behind the shock (Rankine-Hugoniot), and the bubble at the air's pressure and temperature
    g, m2 = gamma[air], MACH**2
    ratio = (g + 1) * m2 / ((g - 1) * m2 + 2)
    p2 = P0 * (1 + 2 * g / (g + 1) * (m2 - 1))
    u2 = -MACH * np.sqrt(g * P0 / RHO_AIR) * (1 - 1 / ratio)
    rho_bubble = RHO_AIR * R_AIR / R_BUBBLE[bubble]

    x_left, x_shock = -N_LEFT * HEIGHT, N_AHEAD * HEIGHT
    x_right = x_shock + N_BEHIND * HEIGHT / ratio
    walls = sorted(p["point"][0] for p in case["boundaries"]["mirror_planes"] if p["normal"][0] != 0)
    if not np.allclose(walls, [x_left, x_right], rtol=0, atol=1e-9):
        raise SystemExit(f"{args.input}: the walls are at x = {walls}, the Particles fill [{x_left}, {x_right}]")

    # Square cells ahead of the shock; behind it the same mass per Particle, so columns `ratio` times
    # closer, which is how the shock itself leaves them.
    s = HEIGHT / args.ny
    ahead = lattice(x_left, (N_LEFT + N_AHEAD) * args.ny, s, args.ny, s)
    behind = lattice(x_shock, N_BEHIND * args.ny, s / ratio, args.ny, s)
    points = np.vstack([ahead, behind])
    in_bubble = np.hypot(points[:, 0], points[:, 1]) < RADIUS
    shocked = np.arange(len(points)) >= len(ahead)

    rho = np.where(in_bubble, rho_bubble, np.where(shocked, ratio * RHO_AIR, RHO_AIR))
    p = np.where(shocked, p2, P0)
    v = np.zeros_like(points)
    v[shocked, 0] = u2
    eint = p / ((np.where(in_bubble, gamma[bubble], g) - 1) * rho)
    path = args.input.parent / source["path"]
    write_vtkhdf(path, points, {"part_id": in_bubble.astype(np.int32), "rho": rho, "eint": eint, "v": v})

    for part, mass in ((air, RHO_AIR * s**2), (bubble, rho_bubble * s**2)):
        text, count = re.subn(rf"(part: {part}, *mass: *)[^\s}}]+", rf"\g<1>{float(mass)!r}", text)
        if count != 1:
            raise SystemExit(f"{args.input}: expected one 'part: {part}, mass: ...' in part_map, found {count}")
    args.input.write_text(text)

    print(f"{path}: {len(points)} Particles ({in_bubble.sum()} in the bubble), spacing {s * 1e3:.4g} mm")
    print(f"{args.input}: masses set for --ny {args.ny}")


if __name__ == "__main__":
    main()
