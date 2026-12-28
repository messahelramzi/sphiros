"""Exact Riemann solver for any EOS of eos_models.py (spec §12, build ticket 18).

Each side K is a state (ρ_K, v_K, e_K) of its own model. The star pressure p* solves
f_L(p*) + f_R(p*) + v_R − v_L = 0, with f_K increasing in p:
  - shock (p > p_K): the Rankine–Hugoniot state, τ = 1/ρ found by root-finding on the Hugoniot
    p(1/τ, e_K + ½(p + p_K)(τ_K − τ)) = p from τ_K down (the weak branch); f_K = √((p − p_K)(τ_K − τ));
  - rarefaction (p < p_K): the isentrope de/dρ = p/ρ² from (ρ_K, e_K), integrated by RK4 in ln ρ with
    cubic Hermite interpolation between nodes (both derivatives are known exactly); f_K = ∫_{ρ_K}^{ρ} c/ρ dρ.
Inside a fan, v ∓ ∫ c/ρ dρ is constant and the characteristic v ∓ c passes through x/t (Toro, "Riemann
Solvers and Numerical Methods for Fluid Dynamics", §4.5, with the general EOS of Menikoff & Plohr 1989).

For a stiffened gas it reproduces riemann.py's closed form (test_riemann_eos.py). Vacuum is not handled.
"""
from dataclasses import dataclass
import math

import numpy as np

_TOL = 1e-14


def _bisect(f, a, b, iterations=200):
    """A root of f in [a, b], f(a) and f(b) of opposite signs."""
    fa = f(a)
    for _ in range(iterations):
        m = 0.5 * (a + b)
        fm = f(m)
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
        if abs(b - a) <= _TOL * max(abs(a), abs(b)):
            break
    return 0.5 * (a + b)


@dataclass(frozen=True)
class Side:
    rho: float
    v: float
    e: float
    model: object

    @property
    def p(self):
        return self.model.pressure(self.rho, self.e)

    @property
    def c(self):
        return self.model.c(self.rho, self.e)


class Isentrope:
    """The isentrope through a state, towards lower density: nodes in s = ln ρ of (e, w), w = ∫ c/ρ dρ."""

    def __init__(self, side, step=1e-3, rho_floor=1e-10):
        self.model, self.step = side.model, step
        self.s_floor = math.log(side.rho * rho_floor)
        s, e = math.log(side.rho), side.e
        self.s, self.e, self.w = [s], [e], [0.0]
        self.de, self.dw, self.p = [], [], []
        self._derivatives(s, e)

    def _rates(self, s, e):
        rho = math.exp(s)
        return self.model.pressure(rho, e) / rho, self.model.c(rho, e)  # de/ds, dw/ds

    def _derivatives(self, s, e):
        de, dw = self._rates(s, e)
        self.de.append(de)
        self.dw.append(dw)
        self.p.append(self.model.pressure(math.exp(s), e))

    def _extend(self):
        """One RK4 step down in s."""
        h = -self.step
        s, e, w = self.s[-1], self.e[-1], self.w[-1]
        k1 = self._rates(s, e)
        k2 = self._rates(s + h / 2, e + h / 2 * k1[0])
        k3 = self._rates(s + h / 2, e + h / 2 * k2[0])
        k4 = self._rates(s + h, e + h * k3[0])
        self.s.append(s + h)
        self.e.append(e + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]))
        self.w.append(w + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))
        self._derivatives(self.s[-1], self.e[-1])
        if self.s[-1] < self.s_floor:
            raise ValueError("isentrope: density floor reached (vacuum?)")

    def at(self, s):
        """(ρ, e, w) at s, between nodes by cubic Hermite interpolation."""
        k = min(max(int((self.s[0] - s) / self.step), 0), len(self.s) - 2)
        h = self.s[k + 1] - self.s[k]
        t = (s - self.s[k]) / h
        h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
        e = h00 * self.e[k] + h10 * h * self.de[k] + h01 * self.e[k + 1] + h11 * h * self.de[k + 1]
        w = h00 * self.w[k] + h10 * h * self.dw[k] + h01 * self.w[k + 1] + h11 * h * self.dw[k + 1]
        return math.exp(s), e, w

    def s_at_pressure(self, p):
        """s where the isentrope's pressure is p (below the starting pressure)."""
        while self.p[-1] > p:
            self._extend()
        k = next(i for i, q in enumerate(self.p) if q <= p)
        return _bisect(lambda s: self.model.pressure(*self.at(s)[:2]) - p, self.s[k], self.s[k - 1])


def _hugoniot_tau(side, p):
    """τ behind a shock to pressure p > p_K: the root of the Hugoniot nearest τ_K."""
    tau_k, pk = 1.0 / side.rho, side.p
    h = lambda tau: side.model.pressure(1.0 / tau, side.e + 0.5 * (p + pk) * (tau_k - tau)) - p
    hi, lo = tau_k, tau_k
    while h(lo) < 0:
        hi, lo = lo, lo * 0.98
        if lo < 1e-6 * tau_k:
            raise ValueError("hugoniot: no shock state found")
    return _bisect(h, lo, hi)


class Wave:
    """One side's wave curve: f_K(p) and the states behind the wave."""

    def __init__(self, side):
        self.side = side
        self.isentrope = Isentrope(side)

    def f(self, p):
        s = self.side
        if p > s.p:
            tau = _hugoniot_tau(s, p)
            return math.sqrt((p - s.p) * (1.0 / s.rho - tau))
        if p == s.p:
            return 0.0
        return self.isentrope.at(self.isentrope.s_at_pressure(p))[2]

    def behind(self, p):
        """(ρ, e) behind the wave at pressure p."""
        s = self.side
        if p > s.p:
            tau = _hugoniot_tau(s, p)
            return 1.0 / tau, s.e + 0.5 * (p + s.p) * (1.0 / s.rho - tau)
        if p == s.p:
            return s.rho, s.e
        return self.isentrope.at(self.isentrope.s_at_pressure(p))[:2]


def star(left, right):
    """(p*, v*) and both wave curves: the root of f_L + f_R + v_R − v_L, bracketed by doubling and by
    steps of 10 % down (above 0: vacuum is not handled; small steps keep a rarefaction's isentrope from
    being integrated far past p*, which is costly for the water model), then bisected."""
    wl, wr = Wave(left), Wave(right)
    g = lambda p: wl.f(p) + wr.f(p) + right.v - left.v
    lo, hi = min(left.p, right.p), max(left.p, right.p)
    if lo <= 0:  # a side at zero pressure: start above it, as a rarefaction reaches p = 0 only at vacuum
        lo = 1e-6 * hi
    while g(lo) > 0:
        lo *= 0.9
    while g(hi) < 0:
        hi = hi * 2 if hi > 0 else hi / 2 + 1.0
    p = _bisect(g, lo, hi)
    return p, 0.5 * (left.v + right.v) + 0.5 * (wr.f(p) - wl.f(p)), wl, wr


def _sample_side(wave, p_star, v_star, xi, sign, behind):
    """(ρ, v, p, e) at ξ = x/t on side K; sign −1 for the left, +1 for the right; `behind`: the state
    (ρ*, e*) behind the wave, wave.behind(p_star), computed once per side."""
    s = wave.side
    rho_star, e_star = behind
    if p_star > s.p:  # shock
        m = math.sqrt((p_star - s.p) / (1.0 / s.rho - 1.0 / rho_star))
        if sign * (xi - (s.v + sign * m / s.rho)) > 0:
            return s.rho, s.v, s.p, s.e
        return rho_star, v_star, p_star, e_star
    c_star = s.model.c(rho_star, e_star)
    if sign * (xi - (s.v + sign * s.c)) > 0:
        return s.rho, s.v, s.p, s.e
    if sign * (xi - (v_star + sign * c_star)) < 0 or p_star == s.p:
        return rho_star, v_star, p_star, e_star
    # Inside the fan: v(s) = v_K + sign·w(s), and the characteristic v + sign·c passes through ξ.
    iso = wave.isentrope

    def characteristic(sv):
        rho, e, w = iso.at(sv)
        return s.v + sign * w + sign * s.model.c(rho, e) - xi

    sv = _bisect(characteristic, iso.s_at_pressure(p_star), math.log(s.rho))
    rho, e, w = iso.at(sv)
    return rho, s.v + sign * w, s.model.pressure(rho, e), e


def sample(left, right, x0, t, x, solution=None):
    """ρ, v, p and the specific internal energy e at positions x (array) and time t > 0, for an interface
    at x0. Each point takes the material of its side of the contact. `solution`: star(left, right) when
    already computed, which a costly model reuses across samplings."""
    p_star, v_star, wl, wr = solution or star(left, right)
    x = np.asarray(x, dtype=float)
    out = np.empty((4, x.size))
    behind = {}  # per side: the state behind its wave, the same at every point
    for k, xk in enumerate(x.ravel()):
        xi = (xk - x0) / t
        wave, sign = (wl, -1.0) if xi < v_star else (wr, 1.0)
        if sign not in behind:
            behind[sign] = wave.behind(p_star)
        out[:, k] = _sample_side(wave, p_star, v_star, xi, sign, behind[sign])
    return tuple(row.reshape(x.shape) for row in out)


def wave_speeds(left, right):
    """The fastest left- and right-going signal speeds: shock speeds or rarefaction heads."""
    p_star, _, wl, wr = star(left, right)
    speeds = []
    for wave, sign in ((wl, -1.0), (wr, 1.0)):
        s = wave.side
        if p_star > s.p:
            rho_star, _ = wave.behind(p_star)
            speeds.append(s.v + sign * math.sqrt((p_star - s.p) / (1.0 / s.rho - 1.0 / rho_star)) / s.rho)
        else:
            speeds.append(s.v + sign * s.c)
    return tuple(speeds)
