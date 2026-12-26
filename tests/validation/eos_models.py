"""Reference EOS models (spec §4.1, build ticket 18), independent of the C++ ones in src/eos.

Each model gives the pressure p(ρ, e) from its formula and nothing else: the speed of sound comes from
the thermodynamic identity c² = ∂p/∂ρ|_e + (p/ρ²) ∂p/∂e|_ρ, with both derivatives taken by complex step
(exact to round-off for an analytic p), so it checks the hand-derived sound speeds of the C++ types.
Clamps compare real parts, which keeps the complex step through them.

The C++ unit tests (tests/eos/eos_point.cpp) quote values printed by `python3 eos_models.py`; the
exact Riemann solver for general EOS (riemann_eos.py) and the 1D cases use these models.
"""
from dataclasses import dataclass
import cmath
import math

_STEP = 1e-30  # the complex step, relative to ρ and to max(|e|, 1)


def _max(a, b):
    """max on real parts, keeping the imaginary part of the chosen argument."""
    return a if a.real >= b.real else b


def _min(a, b):
    """min on real parts, keeping the imaginary part of the chosen argument."""
    return a if a.real <= b.real else b


class Model:
    """p(ρ, e) from the subclass; c and the inverse e(ρ, p) from it."""

    barotropic = False  # p does not depend on e

    def p(self, rho, e):
        raise NotImplementedError

    def pressure(self, rho, e):
        """p as a float."""
        return float(self.p(complex(rho), complex(e)).real)

    def derivatives(self, rho, e):
        """(∂p/∂ρ|_e, ∂p/∂e|_ρ) by complex step."""
        hr, he = _STEP * rho, _STEP * max(abs(e), 1.0)
        return (self.p(complex(rho, hr), complex(e)).imag / hr, self.p(complex(rho), complex(e, he)).imag / he)

    def c(self, rho, e):
        """The speed of sound from the thermodynamic identity, √max(c², 0)."""
        dp_drho, dp_de = self.derivatives(rho, e)
        c2 = dp_drho + self.pressure(rho, e) / rho**2 * dp_de
        return math.sqrt(max(c2, 0.0))

    def energy(self, rho, p):
        """e with p(ρ, e) = p, by the secant method (p is linear in e for every model here)."""
        if self.barotropic:
            raise ValueError(f"{type(self).__name__} is barotropic: e does not follow from p")
        e0, e1 = 0.0, 1.0
        f0, f1 = self.pressure(rho, e0) - p, self.pressure(rho, e1) - p
        for _ in range(50):
            if f1 == f0:
                break
            e0, e1 = e1, e1 - f1 * (e1 - e0) / (f1 - f0)
            f0, f1 = f1, self.pressure(rho, e1) - p
            if abs(e1 - e0) <= 1e-15 * max(abs(e1), 1.0):
                break
        return e1

    def yaml(self, name):
        """The `eos` entry of an input file."""
        keys = ", ".join(f"{k}: {v!r}" for k, v in self.keys().items())
        return f"{{name: {name}, type: {self.type_name}, {keys}}}"


@dataclass(frozen=True)
class StiffenedGas(Model):
    gamma: float
    pinf: float = 0.0
    type_name = "StiffenedGas"

    def p(self, rho, e):
        return (self.gamma - 1.0) * rho * e - self.gamma * self.pinf

    def energy(self, rho, p):
        return (p + self.gamma * self.pinf) / ((self.gamma - 1.0) * rho)

    def keys(self):
        return {"gamma": self.gamma, "pinf": self.pinf}


@dataclass(frozen=True)
class Tait(Model):
    rho0: float
    B: float
    gamma: float
    A: float = 0.0
    pcutoff: float = 0.0
    type_name = "Tait"
    barotropic = True

    def p(self, rho, e):
        return _max(self.B * ((rho / self.rho0) ** self.gamma - 1.0) + self.A, complex(self.pcutoff))

    def c(self, rho, e):
        """Of the unclamped p, as the reference code: the clamp does not silence the material."""
        return math.sqrt((self.B * ((complex(rho, _STEP * rho) / self.rho0) ** self.gamma)).imag / (_STEP * rho))

    def keys(self):
        return {"rho0": self.rho0, "B": self.B, "gamma": self.gamma, "A": self.A, "pcutoff": self.pcutoff}


def _burn(rho0, v_cj, rho):
    """The burn fraction F = clamp((1 − V)/(1 − V_CJ), 0, 1), V = ρ₀/ρ; 1 without v_cj (v_cj = 1)."""
    if v_cj >= 1.0:
        return complex(1.0)
    return _min(_max((1.0 - rho0 / rho) / (1.0 - v_cj), complex(0.0)), complex(1.0))


@dataclass(frozen=True)
class JWL(Model):
    rho0: float
    A: float
    B: float
    R1: float
    R2: float
    omega: float
    v_cj: float = 1.0
    type_name = "JWL"

    def p(self, rho, e):
        v = self.rho0 / rho
        p = (self.A * (1.0 - self.omega / (self.R1 * v)) * cmath.exp(-self.R1 * v)
             + self.B * (1.0 - self.omega / (self.R2 * v)) * cmath.exp(-self.R2 * v) + self.omega * rho * e)
        return _burn(self.rho0, self.v_cj, rho) * p

    def keys(self):
        return {"rho0": self.rho0, "A": self.A, "B": self.B, "R1": self.R1, "R2": self.R2, "omega": self.omega,
                "v_cj": self.v_cj}


@dataclass(frozen=True)
class JWLIsentropic(Model):
    rho0: float
    A: float
    B: float
    C: float
    R1: float
    R2: float
    omega: float
    v_cj: float = 1.0
    type_name = "JWLIsentropic"
    barotropic = True

    def p(self, rho, e):
        v = self.rho0 / rho
        p = self.A * cmath.exp(-self.R1 * v) + self.B * cmath.exp(-self.R2 * v) + self.C * v ** (-(1.0 + self.omega))
        return _burn(self.rho0, self.v_cj, rho) * p

    def keys(self):
        return {"rho0": self.rho0, "A": self.A, "B": self.B, "C": self.C, "R1": self.R1, "R2": self.R2,
                "omega": self.omega, "v_cj": self.v_cj}


@dataclass(frozen=True)
class MieGruneisen(Model):
    rho0: float
    c0: float
    gamma0: float
    S1: float
    S2: float = 0.0
    S3: float = 0.0
    a: float = 0.0
    type_name = "MieGruneisen"

    def p(self, rho, e):
        mu = rho / self.rho0 - 1.0
        k = self.rho0 * self.c0**2
        if mu.real > 0:  # compression
            num = k * mu * (1.0 + (1.0 - 0.5 * self.gamma0) * mu - 0.5 * self.a * mu**2)
            den = 1.0 - (self.S1 - 1.0) * mu - self.S2 * mu**2 / (mu + 1.0) - self.S3 * mu**3 / (mu + 1.0) ** 2
            cold = num / den**2
        else:  # tension
            cold = k * mu
        return cold + (self.gamma0 + self.a * mu) * self.rho0 * e

    def keys(self):
        return {"rho0": self.rho0, "c0": self.c0, "gamma0": self.gamma0, "S1": self.S1, "S2": self.S2,
                "S3": self.S3, "a": self.a}


# The reference code's parameter sets, with their units.
TNT_CGS = JWL(1.63, 5.484e12, 9.375e10, 4.94, 1.21, 0.28)                 # g/cm³, dyn/cm² (case 05)
EXPLOSIVE_MBAR = JWL(1.7, 5.4094, 0.093726, 4.5, 1.1, 0.35)              # g/cm³, Mbar (case 06)
PBX9501_ISENTROPE = JWLIsentropic(1.84, 8.545, 0.20493, 0.00754, 4.6, 1.35, 0.25)  # Mbar
WATER_TAIT_CGS = Tait(1.0, 3.31e9, 7.15, 1.0e6, 220.2726)                # g/cm³, dyn/cm² (case 05)
WATER_GRUNEISEN_MBAR = MieGruneisen(1.0, 0.1484, 0.11, 1.979, 0.0, 0.0, 3.0)  # g/cm³, cm/µs (case 06)


if __name__ == "__main__":  # the values quoted by tests/eos/eos_point.cpp
    checks = [
        ("Tait water", WATER_TAIT_CGS, [(1.0, 0.0), (1.05, 0.0), (0.98, 0.0)]),
        ("JWL TNT", TNT_CGS, [(1.63, 4.2181595e10), (0.8, 2.0e10), (2.0, 5.0e10)]),
        ("JWL TNT burn 0.74", JWL(1.63, 5.484e12, 9.375e10, 4.94, 1.21, 0.28, 0.74), [(1.9, 4.0e10), (2.5, 4.0e10)]),
        ("JWL isentrope", PBX9501_ISENTROPE, [(1.84, 0.0), (2.4, 0.0), (1.2, 0.0)]),
        ("JWL isentrope burn 0.74", JWLIsentropic(1.84, 8.545, 0.20493, 0.00754, 4.6, 1.35, 0.25, 0.7403311),
         [(2.1, 0.0)]),
        ("Gruneisen water", WATER_GRUNEISEN_MBAR, [(1.2, 0.01), (0.9, 0.01), (1.0, 0.02)]),
        ("Gruneisen S2 S3", MieGruneisen(2.7, 0.53, 1.97, 1.5, 0.3, 0.1, 0.48), [(3.0, 0.05)]),
    ]
    for label, model, states in checks:
        for rho, e in states:
            print(f"{label:28s} rho {rho!r:8} e {e!r:14} p {model.pressure(rho, e)!r:24} c {model.c(rho, e)!r}")
