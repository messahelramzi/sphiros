"""The 2D validation cases, each on a ladder of linear
resolutions (Particles per unit length along x), so their convergence orders compare with 1D's.

  - sod_2d: planar Sod (γ = 1.4, the states of examples/sod.yaml) on the strip [0, 1] × [0, 0.05], with
    mirror planes on all four sides, so the mirror-ghost corners are exercised. Both sides have the same
    spacing: equal masses would need a spacing ratio of √8, which no lattice gives. Exact: the 1D Riemann
    solution in x; v_y must stay 0.
  - sedov_2d: Sedov–Taylor, cylindrical, on the quarter [0, 1]² with symmetry planes at x = 0 and y = 0
    and walls at x = 1 and y = 1 (no wave reaches them by t_end): ρ₀ = 1, p₀ = 1e-5, γ = 1.4, E = 1 for
    the whole plane. The quarter's E / 4 is the internal energy of its 2 × 2 corner Particles. At
    t_end = 0.25 the shock is at r ≈ 0.50. Exact: sedov.Sedov, radial velocity. Density diffusion is off
    (alpha_rho: 0): with the default 0.5 the interior pressure falls to an eighth of the
    exact plateau at n = 100 and the pressure L1 grows with resolution.

Both run with the default, energy-conserving radial viscosity and with the initial density
smoothing (initial_density: {method: summation, shepard: true}): it keeps each
Particle's pressure and recomputes eint at the smoothed density. Planar Sod runs with each discretisation:
its masses differ across the contact, where the three differ.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from riemann import State, internal_energy, sample
from sedov import Sedov

# Slip planes on the four sides of [0, 1] × [0, top].
MIRRORS_BOX = (
    "[ {{point: [0.0, 0.0], normal: [-1.0, 0.0], type: slip}}, "
    "{{point: [1.0, 0.0], normal: [1.0, 0.0], type: slip}},\n"
    "                    {{point: [0.0, 0.0], normal: [0.0, -1.0], type: slip}}, "
    "{{point: [0.0, {top!r}], normal: [0.0, 1.0], type: slip}} ]"
)


def _yaml(
    name,
    eos,
    parts,
    lattice,
    cfl,
    end_time,
    top,
    prefix,
    dissipation=None,
    discretisation="number_density",
    summation=True,
):
    return "\n".join(
        [
            f"simulation:       {{name: {name}, dimension: 2, units: SI}}",
            f"eos:              [ {eos} ]",
            "material_models:  [ {name: inviscid, type: Inviscid} ]",
            f"parts:            [ {parts} ]",
            "particles:",
            "  lattice:",
            *lattice,
            f"solver:           {{discretisation: {discretisation}, kernel: {{type: gaussian, eta: 1.2}}"
            + (
                f", dissipation: {{{', '.join(f'{k}: {v!r}' for k, v in sorted(dissipation.items()))}}}"
                if dissipation
                else ""
            )
            + (", initial_density: {method: summation, shepard: true}" if summation else "")
            + "}",
            f"time_integration: {{scheme: leapfrog, cfl: {cfl!r}, end_time: {end_time!r}}}",
            "boundaries:",
            "  mirror_planes:  " + MIRRORS_BOX.format(top=top),
            f"output:           {{prefix: {prefix}, every: {{time: {end_time!r}}}, fields: [rho, p, eint, v, mass]}}",
            "",
        ]
    )


@dataclass(frozen=True)
class PlanarSod2D:
    name: str = "sod_2d"
    height: float = 0.05
    end_time: float = 0.2
    cfl: float = 0.3
    ladder: tuple = (100, 200, 400, 800)  # Particles per unit length
    gamma: float = 1.4
    left: tuple = (1.0, 1.0)  # (ρ, p)
    right: tuple = (0.125, 0.1)
    gated: tuple = ("rho", "v", "p", "eint")  # fields of the regression gate
    planar: bool = True  # v_y must stay 0
    discretisations: tuple = ("number_density", "mass", "volume")  # run; the masses differ across the contact
    order_gated: tuple = ("number_density",)  # mass and volume: orders reported (test_gates_2d.py)

    def particles(self, n):
        return n * round(n * self.height)

    def yaml(self, n, prefix, discretisation="number_density", summation=True):
        s = 1.0 / n
        lattice = []
        for part, lo, hi, (rho, p) in (("left", 0.0, 0.5, self.left), ("right", 0.5, 1.0, self.right)):
            eint = internal_energy(self.gamma, 0.0, rho, p)
            lattice.append(
                f"    - {{part: {part}, box: [[{lo!r}, 0.0], [{hi!r}, {self.height!r}]], spacing: {s!r}, "
                f"state: {{rho: {rho!r}, eint: {eint!r}}}}}"
            )
        return _yaml(
            self.name,
            f"{{name: gas, type: IdealGas, gamma: {self.gamma!r}}}",
            "{name: left, eos: gas, material_model: inviscid}, {name: right, eos: gas, material_model: inviscid}",
            lattice,
            self.cfl,
            self.end_time,
            self.height,
            prefix,
            discretisation=discretisation,
            summation=summation,
        )

    def exact(self, state):
        """ρ, v (the x component; the Particle's v is its v_x), p, eint at the Particles."""
        left = State(self.left[0], 0.0, self.left[1], self.gamma)
        right = State(self.right[0], 0.0, self.right[1], self.gamma)
        rho, v, p, eint = sample(left, right, 0.5, state["time"], state["points"][:, 0])
        return {"rho": rho, "v": v, "p": p, "eint": eint}

    def numerical(self, state):
        return {"rho": state["rho"], "v": state["vel"][:, 0], "p": state["p"], "eint": state["eint"]}


@dataclass(frozen=True)
class Sedov2D:
    name: str = "sedov_2d"
    end_time: float = 0.25
    cfl: float = 0.3
    ladder: tuple = (25, 50, 100, 200)  # Particles per unit length
    gamma: float = 1.4
    rho0: float = 1.0
    p0: float = 1.0e-5
    energy: float = 1.0  # the whole plane's; the quarter holds a quarter
    hot: int = 2  # the hot corner is hot × hot Particles
    gated: tuple = ("rho", "v", "p")  # eint is +∞ at the centre of the exact solution: reported only
    dissipation: tuple = (("alpha_rho", 0.0),)  # (key, value) pairs: the dataclass is frozen
    planar: bool = False
    discretisations: tuple = ("number_density",)  # one mass: mass is number_density; volume is not gated here
    order_gated: tuple = ("number_density",)

    def particles(self, n):
        return n * n

    def yaml(self, n, prefix, summation=True):
        s, k = 1.0 / n, self.hot
        u0 = internal_energy(self.gamma, 0.0, self.rho0, self.p0)
        u_hot = (self.energy / 4.0) / (k * k * self.rho0 * s * s)  # lattice mass: ρ s^D
        a = k * s
        boxes = ((0.0, 0.0, a, a, u_hot), (a, 0.0, 1.0, a, u0), (0.0, a, 1.0, 1.0, u0))
        lattice = [
            f"    - {{part: gas, box: [[{x0!r}, {y0!r}], [{x1!r}, {y1!r}]], spacing: {s!r}, "
            f"state: {{rho: {self.rho0!r}, eint: {eint!r}}}}}"
            for x0, y0, x1, y1, eint in boxes
        ]
        return _yaml(
            self.name,
            f"{{name: gas, type: IdealGas, gamma: {self.gamma!r}}}",
            "{name: gas, eos: gas, material_model: inviscid}",
            lattice,
            self.cfl,
            self.end_time,
            1.0,
            prefix,
            dict(self.dissipation),
            summation=summation,
        )

    @cached_property
    def solution(self):
        return Sedov(gamma=self.gamma, nu=2, rho0=self.rho0, energy=self.energy, p0=self.p0)

    def exact(self, state):
        r = np.hypot(state["points"][:, 0], state["points"][:, 1])
        rho, v, p, eint = self.solution.sample(r, state["time"])
        return {"rho": rho, "v": v, "p": p, "eint": eint}

    def numerical(self, state):
        x = state["points"][:, :2]
        r = np.hypot(x[:, 0], x[:, 1])
        radial = np.sum(state["vel"][:, :2] * x, axis=1) / r
        return {"rho": state["rho"], "v": radial, "p": state["p"], "eint": state["eint"]}


CASES = {"sod_2d": PlanarSod2D(), "sedov_2d": Sedov2D()}
