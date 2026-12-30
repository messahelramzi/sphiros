"""The 2D viscous validation cases, Navier–Stokes with a Newtonian fluid, each on a ladder of
linear resolutions n (Particles per unit length) with an exact solution of the incompressible equations:

  - shear_layer: v_x = ±v₀ on either side of y = 0, periodic in x on [0, 0.4], slip walls at y = ±0.5;
    exact v_x = v₀ erf(y / (2√(νt))). The walls sit where the exact layer is flat to 4e-4 of v₀ at t_end.
  - couette: periodic in x on [0, 0.4], a fixed no-slip wall at y = 0 and one moving at v_w at y = H = 1,
    started from rest; exact v_x = v_w y/H − (2v_w/π) Σ_k sin(kπ(1 − y/H)) e^{−k²π²νt/H²} / k, at t_end a
    third of the way to the linear steady state.
  - taylor_green: periodic in x and y on [0, 1]², v = V (sin kx cos ky, −cos kx sin ky) e^{−2νk²t} with
    k = 2π, and the matching pressure p₀ + (ρV²/4)(cos 2kx + cos 2ky) e^{−4νk²t} at t = 0 (as eint at the
    uniform ρ: states are density and internal energy). Per-Particle velocities need a particle file,
    written here with h5py.

The fluid is an ideal gas (γ = 1.4) at ρ = 1, p₀ = 1 (c ≈ 1.2), so the Mach number is at most 0.085 and
the flows are incompressible to O(Ma²). A larger p₀ is worse, not better: at p₀ = 10 (Ma 0.03) the
SPH gradient's zeroth-order error on the background pressure, once the lattice deforms, outweighs the
dynamic pressure ρV² a thousandfold and the Taylor–Green vortex reverses, with or without viscosity.

The artificial viscosity is kept at α_v = 0.1 (α_ρ = α_u = 0). The Newtonian stress is built from the
SPH ∇v, which does not see a lattice-scale zig-zag, so on its own it leaves that mode undamped: Couette's
impulsive start excites it, and with α_v = 0 the velocity scatter grows with resolution (L1 2.1e-3 at
n = 40, 3.1e-3 at 80). α_v = 0.1 damps it (7.5e-4, 6.4e-4) while adding a viscosity of order
α_v c h / 8 ≈ 2e-4 at n = 80, against ν = 0.01 to 0.05. Every run starts with the initial density
smoothing, as the other 2D cases.

The velocity errors level off at 5e-4 to 1.5e-3 (0.5–1.5% of the velocity scale): the floor of SPH at a
fixed η on a sheared lattice. As the rows slide past each other the kernel sums change with their
offset, an error that does not shrink with the spacing at fixed h / spacing. It shows on a periodic
shear wave v_x = V sin 2πy (no wall): the amplitude's error swings between −6.7e-4 and +7.7e-4 as the
rows slide, with the decay rate right on average; η = 1.5 lowers it about threefold. Couette sits on that
floor from n = 20 (L1 8.0e-4, 7.5e-4, 6.4e-4), so its order is reported, not gated (order_gated = ());
the shear layer (order 0.6) and Taylor–Green (1.1) are still resolution-limited and are gated.

Taylor–Green runs at ν = 0.05 to t = 0.25 (amplitude factor 0.37): SPH without viscosity loses
amplitude to particle disorder (half of it by t = 1 at n = 40), so the physical decay must dominate.

The error measure is the SPH-volume weighted L1 of the velocity, |v − v_exact| (the Euclidean norm),
over Σ V_i.
"""

from dataclasses import dataclass
from math import erf, pi
from pathlib import Path

import numpy as np

GAMMA, RHO0, P0 = 1.4, 1.0, 1.0
U0 = P0 / ((GAMMA - 1.0) * RHO0)
DISSIPATION = "{alpha_rho: 0.0, alpha_v: 0.1, alpha_eint: 0.0}"


def _yaml(name, mu, particles, end_time, boundaries, prefix, discretisation, summation, cfl=0.3):
    return "\n".join(
        [
            f"simulation:       {{name: {name}, dimension: 2, units: SI}}",
            f"eos:              [ {{name: gas, type: IdealGas, gamma: {GAMMA!r}}} ]",
            f"material_models:  [ {{name: fluid, type: Newtonian, mu: {mu!r}}} ]",
            "parts:            [ {name: fluid, eos: gas, material_model: fluid} ]",
            "particles:",
            *particles,
            f"solver:           {{discretisation: {discretisation}, kernel: {{type: gaussian, eta: 1.2}}, "
            f"dissipation: {DISSIPATION}"
            + (", initial_density: {method: summation, shepard: true}" if summation else "")
            + "}",
            f"time_integration: {{scheme: leapfrog, cfl: {cfl!r}, end_time: {end_time!r}}}",
            "boundaries:",
            *boundaries,
            f"output:           {{prefix: {prefix}, every: {{time: {end_time!r}}}, fields: [rho, p, eint, v, mass]}}",
            "",
        ]
    )


def _box(lo, hi, s, v=(0.0, 0.0)):
    return (
        f"    - {{part: fluid, box: [[{lo[0]!r}, {lo[1]!r}], [{hi[0]!r}, {hi[1]!r}]], spacing: {s!r}, "
        f"state: {{rho: {RHO0!r}, eint: {U0!r}, v: [{v[0]!r}, {v[1]!r}]}}}}"
    )


@dataclass(frozen=True)
class ShearLayer:
    name: str = "shear_layer"
    length: float = 0.4  # the periodic length in x
    v0: float = 0.1
    nu: float = 0.01
    end_time: float = 1.0
    ladder: tuple = (20, 40, 80)
    gated: tuple = ("v",)
    discretisations: tuple = ("number_density", "mass", "volume")
    order_gated: tuple = ("number_density",)

    def particles(self, n):
        return round(self.length * n) * n

    def yaml(self, n, prefix, discretisation="number_density", summation=True):
        s = 1.0 / n
        lattice = [
            "  lattice:",
            _box((0.0, -0.5), (self.length, 0.0), s, (-self.v0, 0.0)),
            _box((0.0, 0.0), (self.length, 0.5), s, (self.v0, 0.0)),
        ]
        walls = [
            "  periodic:       [ {axis: x, range: [0.0, " + repr(self.length) + "]} ]",
            "  mirror_planes:  [ {point: [0.0, -0.5], normal: [0.0, -1.0], type: slip}, "
            "{point: [0.0, 0.5], normal: [0.0, 1.0], type: slip} ]",
        ]
        return _yaml(self.name, self.nu * RHO0, lattice, self.end_time, walls, prefix, discretisation, summation)

    def exact_velocity(self, points, t):
        y = points[:, 1]
        vx = self.v0 * np.array([erf(yi / (2.0 * np.sqrt(self.nu * t))) for yi in y])
        return np.stack([vx, np.zeros_like(vx)], axis=1)


@dataclass(frozen=True)
class Couette:
    name: str = "couette"
    length: float = 0.4
    height: float = 1.0
    v_wall: float = 0.1
    nu: float = 0.05
    end_time: float = 2.0
    terms: int = 400
    ladder: tuple = (20, 40, 80)
    gated: tuple = ("v",)
    discretisations: tuple = ("number_density", "mass", "volume")
    order_gated: tuple = ()  # on the fixed-η floor from n = 20: order reported (see the module docstring)

    def particles(self, n):
        return round(self.length * n) * round(self.height * n)

    def yaml(self, n, prefix, discretisation="number_density", summation=True):
        s = 1.0 / n
        lattice = ["  lattice:", _box((0.0, 0.0), (self.length, self.height), s)]
        walls = [
            "  periodic:       [ {axis: x, range: [0.0, " + repr(self.length) + "]} ]",
            "  mirror_planes:  [ {point: [0.0, 0.0], normal: [0.0, -1.0], type: stick}, "
            f"{{point: [0.0, {self.height!r}], normal: [0.0, 1.0], type: stick, velocity: [{self.v_wall!r}, 0.0]}} ]",
        ]
        return _yaml(self.name, self.nu * RHO0, lattice, self.end_time, walls, prefix, discretisation, summation)

    def exact_velocity(self, points, t):
        eta = points[:, 1] / self.height
        k = np.arange(1, self.terms + 1)[:, None]
        series = np.sum(
            np.sin(k * pi * (1.0 - eta)) * np.exp(-((k * pi) ** 2) * self.nu * t / self.height**2) / k, axis=0
        )
        vx = self.v_wall * (eta - 2.0 / pi * series)
        return np.stack([vx, np.zeros_like(vx)], axis=1)


@dataclass(frozen=True)
class TaylorGreen:
    name: str = "taylor_green"
    v0: float = 0.1
    nu: float = 0.05
    end_time: float = 0.25
    ladder: tuple = (20, 40, 80)
    gated: tuple = ("v",)
    discretisations: tuple = ("number_density", "mass", "volume")
    order_gated: tuple = ("number_density",)

    @property
    def k(self):
        return 2.0 * pi

    def particles(self, n):
        return n * n

    def write_particles(self, n, path):
        """The lattice of n² Particles at the cell centres of [0, 1]², with the Taylor–Green v and the
        eint of its pressure, as a VTKHDF UnstructuredGrid of points (part id 0)."""
        import h5py

        s = 1.0 / n
        c = (np.arange(n) + 0.5) * s
        x, y = np.meshgrid(c, c, indexing="ij")
        x, y = x.ravel(), y.ravel()
        k, v0 = self.k, self.v0
        points = np.stack([x, y, np.zeros_like(x)], axis=1)
        vel = np.stack(
            [v0 * np.sin(k * x) * np.cos(k * y), -v0 * np.cos(k * x) * np.sin(k * y), np.zeros_like(x)], axis=1
        )
        p = P0 + RHO0 * v0**2 / 4.0 * (np.cos(2 * k * x) + np.cos(2 * k * y))
        with h5py.File(path, "w") as f:
            g = f.create_group("VTKHDF")
            g.attrs["Version"] = np.array([2, 1], dtype=np.int64)
            g.attrs.create("Type", np.bytes_("UnstructuredGrid"))
            g.create_dataset("NumberOfPoints", data=np.array([x.size], dtype=np.int64))
            g.create_dataset("NumberOfCells", data=np.array([0], dtype=np.int64))
            g.create_dataset("NumberOfConnectivityIds", data=np.array([0], dtype=np.int64))
            g.create_dataset("Points", data=points)
            g.create_dataset("Offsets", data=np.array([0], dtype=np.int64))
            g.create_dataset("Connectivity", data=np.zeros(0, dtype=np.int64))
            g.create_dataset("Types", data=np.zeros(0, dtype=np.uint8))
            d = g.create_group("PointData")
            d.create_dataset("rho", data=np.full(x.size, RHO0))
            d.create_dataset("eint", data=p / ((GAMMA - 1.0) * RHO0))
            d.create_dataset("v", data=vel)
            d.create_dataset("part", data=np.zeros(x.size))

    def yaml(self, n, prefix, discretisation="number_density", summation=True):
        mass = RHO0 / (n * n)
        source = [
            f"  file: {{path: particles_{n}.vtkhdf, part_field: part, part_map: {{0: {{part: fluid, mass: {mass!r}}}}}}}"
        ]
        walls = ["  periodic:       [ {axis: x, range: [0.0, 1.0]}, {axis: y, range: [0.0, 1.0]} ]"]
        return _yaml(self.name, self.nu * RHO0, source, self.end_time, walls, prefix, discretisation, summation)

    def prepare(self, n, directory):
        """Writes the particle file the input names, next to it."""
        self.write_particles(n, Path(directory) / f"particles_{n}.vtkhdf")

    def decay(self, t):
        return np.exp(-2.0 * self.nu * self.k**2 * t)

    def exact_velocity(self, points, t):
        x, y, k = points[:, 0], points[:, 1], self.k
        a = self.v0 * self.decay(t)
        return np.stack([a * np.sin(k * x) * np.cos(k * y), -a * np.cos(k * x) * np.sin(k * y)], axis=1)


def velocity_error(case, state):
    """{"v": L1 of |v − v_exact|, "v_max": max |v − v_exact|, "rho": L1 of ρ − ρ₀}, SPH-volume weighted."""
    volume = state["mass"] / state["rho"]
    exact = case.exact_velocity(state["points"], state["time"])
    err = np.linalg.norm(state["vel"][:, :2] - exact, axis=1)
    return {
        "v": float(np.sum(volume * err) / np.sum(volume)),
        "v_max": float(np.max(err)),
        "rho": float(np.sum(volume * np.abs(state["rho"] - RHO0)) / np.sum(volume)),
    }


CASES = {"shear_layer": ShearLayer(), "couette": Couette(), "taylor_green": TaylorGreen()}
