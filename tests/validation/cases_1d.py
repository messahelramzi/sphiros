"""The 1D validation cases (spec §12, build ticket 11): the Fortran's 1D_examples 01–03 converted to the
input schema, and examples/sod.yaml, each on a resolution ladder.

`ladder` is the Fortran's 400/800/1600/3200 Particles (sod.yaml: 450 at the coarsest, its own
layout). Time steps (user, 2026-12-24): case 01 keeps the Fortran's fixed dt = 1e-4 at 400 Particles,
halved with each refinement, so dt v_sig / h stays at the 400 rung's 0.08 (a fixed 1e-4 breaks the CFL limit at
3200: dt v_sig / h ≈ 0.7; the archived param.inc allows 1500 Particles at most, so it is not the one the Fortran's
3200 run used, and that run's dt is not recorded); the others
use cfl 0.3, because the Fortran's dt = 1e-7 would take hours on the ladder. End times are those of the Fortran's
archived results, which a rerun reproduced (cases 02 and 03's param.inc in the archive hold other
durations): 0.2, 0.01 and 2.29e-4 (the time of the case 03 exact profile).
"""
from dataclasses import dataclass, field

import re
from pathlib import Path

from riemann import State, internal_energy

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@dataclass(frozen=True)
class Material:
    gamma: float
    pinf: float = 0.0

    def energy(self, rho, p):
        return internal_energy(self.gamma, self.pinf, rho, p)


@dataclass(frozen=True)
class Region:
    lo: float
    hi: float
    rho: float
    p: float
    material: Material
    spacing_at_coarsest: float


@dataclass(frozen=True)
class Case1D:
    name: str
    domain: tuple
    interface: float
    left: Region
    right: Region
    end_time: float
    dt: float = None   # fixed dt at the coarsest rung (divided by the refinement), or
    cfl: float = None  # the CFL number
    ladder: tuple = (1, 2, 4, 8)  # refinement factors of the coarsest spacing
    fortran: dict = field(default_factory=dict)  # resolution -> (archived file, its time)
    example: str = None  # an examples/ input run as is, with only spacing and output changed

    def particles(self, refinement):
        return sum(round((r.hi - r.lo) / (r.spacing_at_coarsest / refinement)) for r in (self.left, self.right))

    def exact_states(self):
        """The left and right Riemann states for riemann.sample."""
        return (State(self.left.rho, 0.0, self.left.p, self.left.material.gamma, self.left.material.pinf),
                State(self.right.rho, 0.0, self.right.p, self.right.material.gamma, self.right.material.pinf))

    def yaml(self, refinement, prefix, conductivity_across_parts=True, summation=False):
        """The input file text for one rung of the ladder."""
        if self.example:
            return self._example_yaml(refinement, prefix, conductivity_across_parts, summation)
        eos, parts = [], []
        materials = {}
        for side in (self.left, self.right):
            if side.material not in materials:
                materials[side.material] = f"gas{len(materials)}"
                m = side.material
                eos.append(f"{{name: {materials[m]}, type: StiffenedGas, gamma: {m.gamma!r}, pinf: {m.pinf!r}}}")
        lattice = []
        for name, side in (("left", self.left), ("right", self.right)):
            parts.append(f"{{name: {name}, eos: {materials[side.material]}, material_model: inviscid}}")
            u = side.material.energy(side.rho, side.p)
            lattice.append(f"    - {{part: {name}, box: [[{side.lo!r}], [{side.hi!r}]], "
                           f"spacing: {side.spacing_at_coarsest / refinement!r}, state: {{rho: {side.rho!r}, u: {u!r}}}}}")
        step = f"dt: {self.dt / refinement!r}" if self.dt else f"cfl: {self.cfl!r}"
        density = ("{method: summation, shepard: true}" if summation else "{method: none}")
        lo, hi = self.domain
        return "\n".join([
            f"simulation:       {{name: {self.name}, dimension: 1, units: SI}}",
            f"eos:              [{', '.join(eos)}]",
            "material_models:  [ {name: inviscid, type: Inviscid} ]",
            f"parts:            [{', '.join(parts)}]",
            "particles:",
            "  lattice:",
            *lattice,
            "solver:",
            "  discretisation:  number_density",
            "  kernel:          {type: gaussian, eta: 1.2}",
            f"  dissipation:     {{conductivity_across_parts: {str(conductivity_across_parts).lower()}}}",
            f"  initial_density: {density}",
            f"time_integration: {{scheme: leapfrog, {step}, end_time: {self.end_time!r}}}",
            "boundaries:",
            f"  mirror_planes:  [ {{point: [{lo!r}], normal: [-1.0], type: slip}}, "
            f"{{point: [{hi!r}], normal: [1.0], type: slip}} ]",
            f"output:           {{prefix: {prefix}, every: {{time: {self.end_time!r}}}, fields: [rho, p, u, v]}}",
            "",
        ])


    def _example_yaml(self, refinement, prefix, conductivity_across_parts, summation):
        """The example's own text with the lattice spacings divided by the refinement, one output at
        t_end and no checkpoint. Its states must be those of the regions, which the exact solution uses."""
        text = (EXAMPLES / self.example).read_text()
        states = [tuple(map(float, m)) for m in re.findall(r"state: \{rho:\s*([^,]+),\s*u:\s*([^,}]+)", text)]
        for (rho, u), side in zip(states, (self.left, self.right)):
            if abs(rho - side.rho) > 1e-12 * side.rho or abs(u - side.material.energy(side.rho, side.p)) > 1e-12 * u:
                raise ValueError(f"{self.example}: lattice state ({rho}, {u}) differs from the case's {side}")
        if len(states) != 2 or f"end_time: {self.end_time}" not in text:
            raise ValueError(f"{self.example}: expected two lattice states and end_time {self.end_time}")
        text = re.sub(r"spacing: ([0-9.eE+-]+)", lambda m: f"spacing: {float(m.group(1)) / refinement!r}", text)
        text = re.sub(r"(?m)^output:.*$", f"output:           {{prefix: {prefix}, every: {{time: {self.end_time!r}}}, "
                                          "fields: [rho, p, u, v]}", text)
        text = re.sub(r"(?m)^checkpoint:.*\n?", "", text)
        text = text.replace("conductivity_across_parts: true",
                            f"conductivity_across_parts: {str(conductivity_across_parts).lower()}")
        if summation:
            text = text.replace("initial_density: {method: none}", "initial_density: {method: summation, shepard: true}")
        return text


AIR_53 = Material(5.0 / 3.0)
AIR_14 = Material(1.4)
WATER_02 = Material(7.15, 3309.0)
WATER_03 = Material(4.4, 6.0e8)

FORTRAN = "data/fortran_1d"

CASES = {
    "01_air_air": Case1D(
        "01_air_air", (0.0, 1.0), 0.5,
        Region(0.0, 0.5, 1.0, 1.0, AIR_53, 2.5e-3), Region(0.5, 1.0, 0.125, 0.1, AIR_53, 2.5e-3),
        end_time=0.2, dt=1.0e-4,
        fortran={n: (f"{FORTRAN}/sph_air_air_pressure_{n}.txt", 0.2001) for n in (400, 800, 1600, 3200)}),
    "02_water_water": Case1D(
        "02_water_water", (0.0, 5.0), 2.5,
        Region(0.0, 2.5, 1.0, 1000.0, WATER_02, 1.25e-2), Region(2.5, 5.0, 1.0, 1.0, WATER_02, 1.25e-2),
        end_time=0.01, cfl=0.3,
        fortran={n: (f"{FORTRAN}/sph_water_water_pressure_{n}.txt", 0.0100001) for n in (400, 800, 1600, 3200)}),
    "03_water_air": Case1D(
        "03_water_air", (0.0, 1.0), 0.7,
        Region(0.0, 0.7, 1000.0, 1.0e9, WATER_03, 2.5e-3), Region(0.7, 1.0, 50.0, 1.0e5, AIR_14, 2.5e-3),
        end_time=2.29e-4, cfl=0.3,
        fortran={n: (f"{FORTRAN}/sph_water_air_pressure_{n}.txt", 2.291e-4) for n in (400, 800, 1600, 3200)}),
    "sod": Case1D(  # examples/sod.yaml itself: equal masses, 400 + 50 Particles at the coarsest
        "sod", (0.0, 1.0), 0.5,
        Region(0.0, 0.5, 1.0, 1.0, AIR_14, 0.00125), Region(0.5, 1.0, 0.125, 0.1, AIR_14, 0.01),
        end_time=0.2, cfl=0.3, example="sod.yaml"),
}
