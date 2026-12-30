"""Reference EOS models, independent of the C++ ones in src/eos.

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
        """Of the unclamped p, as the reference Fortran code: the clamp does not silence the material."""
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
        p = (
            self.A * (1.0 - self.omega / (self.R1 * v)) * cmath.exp(-self.R1 * v)
            + self.B * (1.0 - self.omega / (self.R2 * v)) * cmath.exp(-self.R2 * v)
            + self.omega * rho * e
        )
        return _burn(self.rho0, self.v_cj, rho) * p

    def keys(self):
        return {
            "rho0": self.rho0,
            "A": self.A,
            "B": self.B,
            "R1": self.R1,
            "R2": self.R2,
            "omega": self.omega,
            "v_cj": self.v_cj,
        }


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
        return {
            "rho0": self.rho0,
            "A": self.A,
            "B": self.B,
            "C": self.C,
            "R1": self.R1,
            "R2": self.R2,
            "omega": self.omega,
            "v_cj": self.v_cj,
        }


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
        return {
            "rho0": self.rho0,
            "c0": self.c0,
            "gamma0": self.gamma0,
            "S1": self.S1,
            "S2": self.S2,
            "S3": self.S3,
            "a": self.a,
        }


# The Oldenbourg saturation polynomials of water (Schmidt and Grigull 1989, docs/references.rst):
# ln(p_sat/p_c) = (T_c/T) Σ aᵢ θ^mᵢ,
# ρ_l,sat/ρ_c = 1 + Σ bᵢ θ^nᵢ, ln(ρ_v,sat/ρ_c) = Σ cᵢ θ^kᵢ, θ = 1 − T/T_c.
WATER_PSAT = ((-7.85823, 1.0), (1.83991, 1.5), (-11.7811, 3.0), (22.6705, 3.5), (-15.9393, 4.0), (1.77516, 7.5))
WATER_RHOL = (
    (1.99206, 1 / 3),
    (1.10123, 2 / 3),
    (-0.512506, 5 / 3),
    (-1.75263, 16 / 3),
    (-45.4485, 43 / 3),
    (-6.75615e5, 110 / 3),
)
WATER_RHOV = (
    (-2.02957, 2 / 6),
    (-2.68781, 4 / 6),
    (-5.38107, 8 / 6),
    (-17.3151, 18 / 6),
    (-44.6384, 37 / 6),
    (-64.3486, 71 / 6),
)


@dataclass(frozen=True)
class WaterPhaseChange(Model):
    """Water as liquid, liquid–vapour mixture at saturation, or vapour, SI units.

    T solves the energy balance e = (1 − y) e_l(T) + y e_v(T), with e_l = C_l(T − T₀) + e_l0,
    e_v = C_v(T − T₀) + e_l0 + L_v, the void fraction α = clamp((ρ − ρ_l)/(ρ_v − ρ_l), 0, 1) and the
    vapour mass fraction y = min(αρ_v/ρ, 1), ρ_l and ρ_v the saturation densities at T. Here by
    bisection, then complex Newton steps that carry the complex step through T. Then p is
    K₀((ρ/ρ_l)^γ_l − 1) + p_sat (liquid, α = 0), p_sat (mixture) or (γ_v − 1)ρC_v T (vapour, α = 1).
    c: the thermodynamic identity in the liquid and the vapour; in the mixture Wood's formula,
    1/(ρc²) = α/(ρ_v c_v²) + (1 − α)/(ρ_l c_l²), with each phase's c² at its saturation state.
    """

    gamma_v: float = 1.327
    Lv0: float = 2.5013e6
    el0: float = 617.0
    cv_v: float = 1410.8
    K0: float = 3.3e8
    gamma_l: float = 7.5
    cv_l: float = 4186.0
    T0: float = 273.15
    pc: float = 2.2064e7
    Tc: float = 647.096
    rhoc: float = 322.0
    type_name = "WaterPhaseChange"

    def saturation(self, T):
        """(p_sat, ρ_l, ρ_v) at T (complex T keeps the complex step)."""
        th = 1.0 - T / self.Tc
        psat = self.pc * cmath.exp(self.Tc / T * sum(a * th**m for a, m in WATER_PSAT))
        rhol = self.rhoc * (1.0 + sum(b * th**n for b, n in WATER_RHOL))
        rhov = self.rhoc * cmath.exp(sum(c * th**k for c, k in WATER_RHOV))
        return psat, rhol, rhov

    def fractions(self, rho, T):
        """(α, y) at (ρ, T)."""
        _, rhol, rhov = self.saturation(T)
        alpha = _min(_max((rho - rhol) / (rhov - rhol), complex(0.0)), complex(1.0))
        return alpha, _min(alpha * rhov / rho, complex(1.0))

    def balance(self, rho, e, T):
        """e(T) − e at (ρ, T): zero at the temperature."""
        _, y = self.fractions(rho, T)
        el = self.cv_l * (T - self.T0) + self.el0
        ev = self.cv_v * (T - self.T0) + self.el0 + self.Lv0
        return (1.0 - y) * el + y * ev - e

    def temperature(self, rho, e):
        """T at (ρ, e): bisection on the real parts over [200 K, T_c), then complex Newton steps."""
        lo, hi = 200.0, self.Tc * (1.0 - 1e-12)
        f = lambda T: self.balance(complex(rho.real), complex(e.real), complex(T)).real
        flo = f(lo)
        while hi - lo > 1e-14 * hi:
            mid = 0.5 * (lo + hi)
            fmid = f(mid)
            if (fmid > 0) == (flo > 0):
                lo, flo = mid, fmid
            else:
                hi = mid
        T = complex(0.5 * (lo + hi))
        h = 1e-7 * T.real
        slope = (f(T.real + h) - f(T.real - h)) / (2 * h)
        for _ in range(8):  # the imaginary part converges linearly with this real slope
            T = T - self.balance(rho, e, T) / slope
        return T

    def state(self, rho, e):
        """(T, α) at (ρ, e), floats."""
        T = self.temperature(complex(rho), complex(e))
        return float(T.real), float(self.fractions(complex(rho), T)[0].real)

    def p_phases(self, rho, T):
        """(liquid, mixture, vapour) pressures at (ρ, T)."""
        psat, rhol, _ = self.saturation(T)
        return (self.K0 * ((rho / rhol) ** self.gamma_l - 1.0) + psat, psat, (self.gamma_v - 1.0) * rho * self.cv_v * T)

    def p(self, rho, e):
        T = self.temperature(rho, e)
        alpha, _ = self.fractions(rho, T)
        liquid, mixture, vapour = self.p_phases(rho, T)
        return liquid if alpha.real == 0.0 else (vapour if alpha.real == 1.0 else mixture)

    def _phase_c2(self, phase, rho, e):
        """c² of one phase's pressure at (ρ, e) by the identity, T from the balance of that phase alone."""

        def p(r, en):
            if phase == "liquid":
                T = (en - self.el0) / self.cv_l + self.T0
                return self.p_phases(r, T)[0]
            T = (en - self.el0 - self.Lv0) / self.cv_v + self.T0
            return self.p_phases(r, T)[2]

        hr, he = _STEP * rho, _STEP * max(abs(e), 1.0)
        dp_drho = p(complex(rho, hr), complex(e)).imag / hr
        dp_de = p(complex(rho), complex(e, he)).imag / he
        return dp_drho + float(p(complex(rho), complex(e)).real) / rho**2 * dp_de

    def c(self, rho, e):
        T, alpha = self.state(rho, e)
        if alpha in (0.0, 1.0):
            return Model.c(self, rho, e)
        _, rhol, rhov = (float(v.real) for v in self.saturation(complex(T)))
        cl2 = self._phase_c2("liquid", rhol, self.cv_l * (T - self.T0) + self.el0)
        cv2 = self._phase_c2("vapour", rhov, self.cv_v * (T - self.T0) + self.el0 + self.Lv0)
        return math.sqrt(1.0 / (rho * (alpha / (rhov * cv2) + (1.0 - alpha) / (rhol * cl2))))

    def c_equilibrium(self, rho, e):
        """The thermodynamic sound speed in every phase, the mixture's included (the homogeneous
        equilibrium one, well below Wood's there): the characteristics of p(ρ, e), which the exact
        Riemann solution follows. Wood's c is the code's, for dissipation and the time step."""
        return Model.c(self, rho, e)

    def energy(self, rho, p):
        """e with p(ρ, e) = p: bisection on T over [278 K, T_c), where p increases with T at fixed ρ (below
        ~277 K the liquid's density rises with T, and its pressure falls), then e from the balance."""
        lo, hi = 278.0, self.Tc * (1.0 - 1e-12)

        def pressure_at(T):
            alpha, _ = self.fractions(complex(rho), complex(T))
            liquid, mixture, vapour = (float(v.real) for v in self.p_phases(complex(rho), complex(T)))
            return liquid if alpha.real == 0.0 else (vapour if alpha.real == 1.0 else mixture)

        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if pressure_at(mid) < p else (lo, mid)
        T = 0.5 * (lo + hi)
        return float(self.balance(complex(rho), complex(0.0), complex(T)).real)

    def keys(self):
        return {
            k: getattr(self, k)
            for k in ("gamma_v", "Lv0", "el0", "cv_v", "K0", "gamma_l", "cv_l", "T0", "pc", "Tc", "rhoc")
        }


# The reference Fortran code's parameter sets, with their units.
TNT_CGS = JWL(1.63, 5.484e12, 9.375e10, 4.94, 1.21, 0.28)  # g/cm³, dyn/cm² (case 05)
EXPLOSIVE_MBAR = JWL(1.7, 5.4094, 0.093726, 4.5, 1.1, 0.35)  # g/cm³, Mbar (case 06)
PBX9501_ISENTROPE = JWLIsentropic(1.84, 8.545, 0.20493, 0.00754, 4.6, 1.35, 0.25)  # Mbar
WATER_TAIT_CGS = Tait(1.0, 3.31e9, 7.15, 1.0e6, 220.2726)  # g/cm³, dyn/cm² (case 05)
WATER_GRUNEISEN_MBAR = MieGruneisen(1.0, 0.1484, 0.11, 1.979, 0.0, 0.0, 3.0)  # g/cm³, cm/µs (case 06)


if __name__ == "__main__":  # the values quoted by tests/eos/eos_point.cpp
    checks = [
        ("Tait water", WATER_TAIT_CGS, [(1.0, 0.0), (1.05, 0.0), (0.98, 0.0)]),
        ("JWL TNT", TNT_CGS, [(1.63, 4.2181595e10), (0.8, 2.0e10), (2.0, 5.0e10)]),
        ("JWL TNT burn 0.74", JWL(1.63, 5.484e12, 9.375e10, 4.94, 1.21, 0.28, 0.74), [(1.9, 4.0e10), (2.5, 4.0e10)]),
        ("JWL isentrope", PBX9501_ISENTROPE, [(1.84, 0.0), (2.4, 0.0), (1.2, 0.0)]),
        (
            "JWL isentrope burn 0.74",
            JWLIsentropic(1.84, 8.545, 0.20493, 0.00754, 4.6, 1.35, 0.25, 0.7403311),
            [(2.1, 0.0)],
        ),
        ("Gruneisen water", WATER_GRUNEISEN_MBAR, [(1.2, 0.01), (0.9, 0.01), (1.0, 0.02)]),
        ("Gruneisen S2 S3", MieGruneisen(2.7, 0.53, 1.97, 1.5, 0.3, 0.1, 0.48), [(3.0, 0.05)]),
    ]
    for label, model, states in checks:
        for rho, e in states:
            print(f"{label:28s} rho {rho!r:8} e {e!r:14} p {model.pressure(rho, e)!r:24} c {model.c(rho, e)!r}")
    # WaterPhaseChange (SI): compressed liquid, two mixtures and vapour at four temperatures; states (ρ, e).
    water = WaterPhaseChange()
    for rho, e in [
        (1008.0, 7.0e4),
        (700.0, 8.0e4),
        (10.0, 1.2e5),
        (0.007, 2.53e6),
        (983.0, 3.2e5),
        (680.0, 3.4e5),
        (10.0, 5.0e5),
        (0.13, 2.65e6),
        (899.0, 7.4e5),
        (625.0, 7.8e5),
        (13.7, 1.0e6),
        (2.4, 2.8e6),
        (763.0, 1.17e6),
        (540.0, 1.2e6),
        (38.7, 1.5e6),
        (15.7, 2.92e6),
    ]:
        T, alpha = water.state(rho, e)
        print(
            f"water rho {rho!r:8} e {e!r:10} p {water.pressure(rho, e)!r:24} c {water.c(rho, e)!r:22} "
            f"T {T!r:20} alpha {alpha!r}"
        )
