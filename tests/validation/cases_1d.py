"""The 1D validation cases: six two-material Riemann problems (air/air,
water/water, water/air, and an explosive against air, Tait water and Grüneisen water) and
examples/sod.yaml, each on a resolution ladder.

`ladder` is 400/800/1600/3200 Particles (sod.yaml: 450 at the coarsest, its own layout). Case 01 uses a
fixed dt = 1e-4 at 400 Particles, halved with each refinement, so dt v_sig / h stays at 0.08 on every
rung; the others use cfl 0.3. End times: 0.2, 0.01 and 2.29e-4 for cases 01–03; for cases 04–06, about
three quarters of the time the fastest wave takes to reach a wall. Case 04 uses a fixed dt = 2e-8 at
400 Particles, halved with each refinement: the CFL bound h/v_sig does not limit the acceleration of
the light air Particles next to the explosive (78 000:1 in pressure), which with cfl 0.3 overshoot by
orders of magnitude in the first steps and break the run.

The exact solution of a case whose materials are all stiffened gases is riemann.py's closed form; the
others use riemann_eos.py, for any EOS of eos_models.py.
"""

from dataclasses import dataclass

import re
from pathlib import Path

import eos_models
import riemann
import riemann_eos
from eos_models import JWL, MieGruneisen, StiffenedGas, Tait

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@dataclass(frozen=True)
class Region:
    """One side of the interface: its extent, its state (ρ and p, or ρ and eint for a barotropic
    material), its eos_models model and its Particle spacing at the coarsest rung."""

    lo: float
    hi: float
    rho: float
    p: float
    material: eos_models.Model
    spacing_at_coarsest: float
    eint: float = None  # given instead of p
    v: float = 0.0  # the velocity

    def energy(self):
        return self.eint if self.eint is not None else self.material.energy(self.rho, self.p)

    def pressure(self):
        return self.p if self.p is not None else self.material.pressure(self.rho, self.eint)


@dataclass(frozen=True)
class Case1D:
    name: str
    domain: tuple
    interface: float
    left: Region
    right: Region
    end_time: float
    dt: float = None  # fixed dt at the coarsest rung (divided by the refinement), or
    cfl: float = None  # the CFL number
    ladder: tuple = (1, 2, 4, 8)  # refinement factors of the coarsest spacing
    example: str = None  # an examples/ input run as is, with only spacing and output changed
    units: str = "SI"  # the label written to the input
    window: tuple = None  # (lo, hi): the errors are measured there alone (harness.errors); default the domain

    def particles(self, refinement):
        return sum(round((r.hi - r.lo) / (r.spacing_at_coarsest / refinement)) for r in (self.left, self.right))

    def exact(self, t, x):
        """ρ, v, p, eint of the exact solution at time t and positions x."""
        sides = (self.left, self.right)
        if all(isinstance(s.material, StiffenedGas) for s in sides):
            states = [riemann.State(s.rho, s.v, s.pressure(), s.material.gamma, s.material.pinf) for s in sides]
            return riemann.sample(*states, self.interface, t, x)
        states = [riemann_eos.Side(s.rho, s.v, s.energy(), _EquilibriumSound.of(s.material)) for s in sides]
        if self.name not in _STARS:  # a costly model (the water's): the star state once per case
            _STARS[self.name] = riemann_eos.star(*states)
        return riemann_eos.sample(*states, self.interface, t, x, _STARS[self.name])

    def yaml(self, refinement, prefix, conductivity_across_parts=True, summation=True, discretisation="number_density"):
        """The input file text for one rung of the ladder; summation: the initial density smoothing
        (initial_density: {method: summation, shepard: true}), on by default."""
        if self.example:
            return self._example_yaml(refinement, prefix, conductivity_across_parts, summation, discretisation)
        eos, parts = [], []
        materials = {}
        for side in (self.left, self.right):
            if side.material not in materials:
                materials[side.material] = f"gas{len(materials)}"
                eos.append(side.material.yaml(materials[side.material]))
        lattice = []
        for name, side in (("left", self.left), ("right", self.right)):
            parts.append(f"{{name: {name}, eos: {materials[side.material]}, material_model: inviscid}}")
            eint = side.energy()
            velocity = f", v: [{side.v!r}]" if side.v else ""
            lattice.append(
                f"    - {{part: {name}, box: [[{side.lo!r}], [{side.hi!r}]], "
                f"spacing: {side.spacing_at_coarsest / refinement!r}, "
                f"state: {{rho: {side.rho!r}, eint: {eint!r}{velocity}}}}}"
            )
        step = f"dt: {self.dt / refinement!r}" if self.dt else f"cfl: {self.cfl!r}"
        density = "{method: summation, shepard: true}" if summation else "{method: none}"
        lo, hi = self.domain
        return "\n".join(
            [
                f"simulation:       {{name: {self.name}, dimension: 1, units: {self.units}}}",
                f"eos:              [{', '.join(eos)}]",
                "material_models:  [ {name: inviscid, type: Inviscid} ]",
                f"parts:            [{', '.join(parts)}]",
                "particles:",
                "  lattice:",
                *lattice,
                "solver:",
                f"  discretisation:  {discretisation}",
                "  kernel:          {type: gaussian, eta: 1.2}",
                f"  dissipation:     {{conductivity_across_parts: {str(conductivity_across_parts).lower()}}}",
                f"  initial_density: {density}",
                f"time_integration: {{scheme: leapfrog, {step}, end_time: {self.end_time!r}}}",
                "boundaries:",
                f"  mirror_planes:  [ {{point: [{lo!r}], normal: [-1.0], type: slip}}, "
                f"{{point: [{hi!r}], normal: [1.0], type: slip}} ]",
                f"output:           {{prefix: {prefix}, every: {{time: {self.end_time!r}}}, fields: [rho, p, eint, v]}}",
                "",
            ]
        )

    def _example_yaml(self, refinement, prefix, conductivity_across_parts, summation, discretisation):
        """The example's own text with the lattice spacings divided by the refinement, one output at
        t_end and no checkpoint. Its states must be those of the regions, which the exact solution uses."""
        text = (EXAMPLES / self.example).read_text()
        states = [tuple(map(float, m)) for m in re.findall(r"state: \{rho:\s*([^,]+),\s*eint:\s*([^,}]+)", text)]
        for (rho, eint), side in zip(states, (self.left, self.right)):
            if abs(rho - side.rho) > 1e-12 * side.rho or abs(eint - side.energy()) > 1e-12 * eint:
                raise ValueError(f"{self.example}: lattice state ({rho}, {eint}) differs from the case's {side}")
        if len(states) != 2 or f"end_time: {self.end_time}" not in text:
            raise ValueError(f"{self.example}: expected two lattice states and end_time {self.end_time}")
        text = re.sub(r"spacing: ([0-9.eE+-]+)", lambda m: f"spacing: {float(m.group(1)) / refinement!r}", text)
        text = re.sub(
            r"(?m)^output:.*$",
            f"output:           {{prefix: {prefix}, every: {{time: {self.end_time!r}}}, fields: [rho, p, eint, v]}}",
            text,
        )
        text = re.sub(r"(?m)^checkpoint:.*\n?", "", text)
        text = text.replace(
            "conductivity_across_parts: true", f"conductivity_across_parts: {str(conductivity_across_parts).lower()}"
        )
        if summation:
            text = text.replace(
                "initial_density: {method: none}", "initial_density: {method: summation, shepard: true}"
            )
        if "discretisation:  number_density" not in text:
            raise ValueError(f"{self.example}: expected 'discretisation:  number_density'")
        return text.replace("discretisation:  number_density", f"discretisation:  {discretisation}")


_STARS = {}  # case name → riemann_eos.star of its sides


class _EquilibriumSound:
    """A model's p with its thermodynamic sound speed, where it has one distinct from its own c: the
    water's mixture, whose characteristics move at the equilibrium speed, not at Wood's."""

    def __init__(self, model):
        self.model = model

    @staticmethod
    def of(model):
        return _EquilibriumSound(model) if hasattr(model, "c_equilibrium") else model

    def pressure(self, rho, e):
        return self.model.pressure(rho, e)

    def c(self, rho, e):
        return self.model.c_equilibrium(rho, e)


def _hot_water_pulled_apart(v0, T=550.0, overpressure=1.0e6):
    """Case 07's sides: liquid water at T, p = p_sat(T) + overpressure, moving at ∓v0."""
    water = eos_models.WaterPhaseChange()
    _, rhol, _ = (float(x.real) for x in water.saturation(complex(T)))
    rho = rhol * (1.0 + overpressure / water.K0) ** (1.0 / water.gamma_l)
    e = water.cv_l * (T - water.T0) + water.el0
    return (
        Region(-1.0, 0.0, rho, None, water, 2.0e-3, eint=e, v=-v0),
        Region(0.0, 1.0, rho, None, water, 2.0e-3, eint=e, v=v0),
    )


AIR_53 = StiffenedGas(5.0 / 3.0)
AIR_14 = StiffenedGas(1.4)
WATER_02 = StiffenedGas(7.15, 3309.0)
WATER_03 = StiffenedGas(4.4, 6.0e8)
# Cases 04 and 05 in g, cm, s (pressures in dyn/cm²); case 06 in g, cm, µs (pressures in Mbar). The
# reference Fortran code's parameters: TNT, water as Tait, and an explosive with water as Mie–Grüneisen.
TNT = eos_models.TNT_CGS
WATER_TAIT = eos_models.WATER_TAIT_CGS
EXPLOSIVE = eos_models.EXPLOSIVE_MBAR
WATER_GRUNEISEN = eos_models.WATER_GRUNEISEN_MBAR

CASES = {
    "01_air_air": Case1D(
        "01_air_air",
        (0.0, 1.0),
        0.5,
        Region(0.0, 0.5, 1.0, 1.0, AIR_53, 2.5e-3),
        Region(0.5, 1.0, 0.125, 0.1, AIR_53, 2.5e-3),
        end_time=0.2,
        dt=1.0e-4,
    ),
    "02_water_water": Case1D(
        "02_water_water",
        (0.0, 5.0),
        2.5,
        Region(0.0, 2.5, 1.0, 1000.0, WATER_02, 1.25e-2),
        Region(2.5, 5.0, 1.0, 1.0, WATER_02, 1.25e-2),
        end_time=0.01,
        cfl=0.3,
    ),
    "03_water_air": Case1D(
        "03_water_air",
        (0.0, 1.0),
        0.7,
        Region(0.0, 0.7, 1000.0, 1.0e9, WATER_03, 2.5e-3),
        Region(0.7, 1.0, 50.0, 1.0e5, AIR_14, 2.5e-3),
        end_time=2.29e-4,
        cfl=0.3,
    ),
    "04_explosive_air": Case1D(  # TNT at its reference state against air at 1 bar, 1358:1 in density
        "04_explosive_air",
        (0.0, 400.0),
        200.0,
        Region(0.0, 200.0, 1.63, None, TNT, 1.0, eint=4.2181595e10),
        Region(200.0, 400.0, 1.2e-3, 1.0e6, AIR_14, 1.0),
        end_time=3.0e-4,
        dt=2.0e-8,
        units="g-cm-s",
    ),
    "05_explosive_water_tait": Case1D(  # the reference Fortran code's case 05: TNT against Tait water at rest
        "05_explosive_water_tait",
        (0.0, 400.0),
        200.0,
        Region(0.0, 200.0, 1.63, None, TNT, 1.0, eint=4.2181595e10),
        Region(200.0, 400.0, 1.0, None, WATER_TAIT, 1.0, eint=0.0),
        end_time=4.0e-4,
        cfl=0.3,
        units="g-cm-s",
    ),
    "06_explosive_water_gruneisen": Case1D(  # the reference Fortran code's case 06: E₀ = ρ₀ eint = 0.08 Mbar
        "06_explosive_water_gruneisen",
        (0.0, 400.0),
        200.0,
        Region(0.0, 200.0, 1.7, None, EXPLOSIVE, 1.0, eint=0.08 / 1.7),
        Region(200.0, 400.0, 1.0, None, WATER_GRUNEISEN, 1.0, eint=0.0),
        end_time=350.0,
        cfl=0.3,
        units="g-cm-us",
    ),
    # Cavitation: hot water at 550 K pulled apart at ±10 m/s. A liquid rarefaction to
    # p_sat, then a fan into the liquid–vapour mixture at the equilibrium sound speed (~40× slower), and
    # a cavity of void fraction ~0.2 at rest around x = 0. Measured in |x| ≤ 0.05, which the walls' own
    # waves (the water pushes into them) reach only after t = 0.95/c_l ≈ 5.2e-4.
    "07_water_cavitation": Case1D(
        "07_water_cavitation",
        (-1.0, 1.0),
        0.0,
        *_hot_water_pulled_apart(10.0),
        end_time=4.0e-4,
        cfl=0.3,
        window=(-0.05, 0.05),
    ),
    "sod": Case1D(  # examples/sod.yaml itself: equal masses, 400 + 50 Particles at the coarsest
        "sod",
        (0.0, 1.0),
        0.5,
        Region(0.0, 0.5, 1.0, 1.0, AIR_14, 0.00125),
        Region(0.5, 1.0, 0.125, 0.1, AIR_14, 0.01),
        end_time=0.2,
        cfl=0.3,
        example="sod.yaml",
    ),
}
