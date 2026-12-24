"""Exact Riemann solver for two stiffened gases (spec §12, build ticket 11).

Each side K has its own EOS p = (γ_K − 1) ρ e − γ_K p∞_K; p∞ = 0 is the ideal gas. With p̄ = p + p∞
the stiffened gas behaves as an ideal gas in p̄ (Toro, "Riemann Solvers and Numerical Methods for Fluid
Dynamics", ch. 4, with the substitution of Ivings, Causon & Toro 1998), so the star pressure solves
f_L(p*) + f_R(p*) + u_R − u_L = 0 with Toro's shock / rarefaction branches in p̄_K. Vacuum is not
handled: p* + p∞_K must stay positive on both sides.
"""
from dataclasses import dataclass
import math

import numpy as np


def internal_energy(gamma, pinf, rho, p):
    """Specific internal energy of a stiffened gas: u = (p + γ p∞) / ((γ − 1) ρ)."""
    return (p + gamma * pinf) / ((gamma - 1.0) * rho)


@dataclass(frozen=True)
class State:
    rho: float
    v: float
    p: float
    gamma: float
    pinf: float = 0.0

    @property
    def c(self):
        return math.sqrt(self.gamma * (self.p + self.pinf) / self.rho)

    def energy(self, rho, p):
        """Specific internal energy of this side's material at (ρ, p)."""
        return internal_energy(self.gamma, self.pinf, rho, p)


def _f(p, s):
    """Toro's f_K(p) and its derivative, in p̄ = p + p∞_K."""
    g, pb, pbk = s.gamma, p + s.pinf, s.p + s.pinf
    if pb > pbk:  # shock
        a = 2.0 / ((g + 1.0) * s.rho)
        b = (g - 1.0) / (g + 1.0) * pbk
        root = math.sqrt(a / (pb + b))
        return (pb - pbk) * root, root * (1.0 - 0.5 * (pb - pbk) / (pb + b))
    ratio = pb / pbk  # rarefaction
    return (2.0 * s.c / (g - 1.0) * (ratio ** ((g - 1.0) / (2.0 * g)) - 1.0),
            ratio ** (-(g + 1.0) / (2.0 * g)) / (s.rho * s.c))


def star(left, right):
    """(p*, u*) by Newton on the pressure function, kept above −min(p∞) by bisection safeguarding."""
    lo = -min(left.pinf, right.pinf) + 1e-12 * (1.0 + max(left.p + left.pinf, right.p + right.pinf))
    hi = 10.0 * max(left.p + left.pinf, right.p + right.pinf)
    g = lambda p: _f(p, left)[0] + _f(p, right)[0] + right.v - left.v
    while g(hi) < 0:
        hi *= 10.0
    if g(lo) > 0:
        raise ValueError("vacuum forms: not handled")
    p = 0.5 * (left.p + right.p)
    p = min(max(p, lo), hi)
    for _ in range(200):  # Newton, falling back to bisection inside the bracket [lo, hi]
        (fl, dl), (fr, dr) = _f(p, left), _f(p, right)
        val = fl + fr + right.v - left.v
        if val > 0:
            hi = p
        else:
            lo = p
        step = p - val / (dl + dr)
        p_next = step if lo < step < hi else 0.5 * (lo + hi)
        converged = abs(p_next - p) <= 1e-14 * abs(p_next) or hi - lo <= 1e-14 * abs(hi)
        p = p_next
        if converged:
            break
    else:
        raise RuntimeError(f"star: no convergence (p = {p}, bracket [{lo}, {hi}])")
    u = 0.5 * (left.v + right.v) + 0.5 * (_f(p, right)[0] - _f(p, left)[0])
    return p, u


def _side(s, p_star, u_star, xi, sign):
    """(ρ, v, p) at ξ = x/t on side K; sign −1 for the left, +1 for the right (Toro §4.5)."""
    g, pb_star, pbk = s.gamma, p_star + s.pinf, s.p + s.pinf
    c = s.c
    if pb_star > pbk:  # shock
        speed = s.v + sign * c * math.sqrt((g + 1.0) / (2.0 * g) * pb_star / pbk + (g - 1.0) / (2.0 * g))
        if sign * (xi - speed) > 0:
            return s.rho, s.v, s.p
        q = (g - 1.0) / (g + 1.0)
        return s.rho * (pb_star / pbk + q) / (q * pb_star / pbk + 1.0), u_star, p_star
    c_star = c * (pb_star / pbk) ** ((g - 1.0) / (2.0 * g))
    head, tail = s.v + sign * c, u_star + sign * c_star
    if sign * (xi - head) > 0:
        return s.rho, s.v, s.p
    if sign * (xi - tail) < 0:
        return s.rho * (pb_star / pbk) ** (1.0 / g), u_star, p_star
    # Inside the fan.
    v = 2.0 / (g + 1.0) * (-sign * c + (g - 1.0) / 2.0 * s.v + xi)
    cf = 2.0 / (g + 1.0) * (c - sign * (g - 1.0) / 2.0 * (s.v - xi))
    rho = s.rho * (cf / c) ** (2.0 / (g - 1.0))
    return rho, v, pbk * (cf / c) ** (2.0 * g / (g - 1.0)) - s.pinf


def sample(left, right, x0, t, x):
    """ρ, v, p and the specific internal energy u at positions x (array) and time t > 0, for an
    interface at x0. Each point takes the material of its side of the contact."""
    p_star, u_star = star(left, right)
    x = np.asarray(x, dtype=float)
    out = np.empty((4, x.size))
    for k, xk in enumerate(x.ravel()):
        xi = (xk - x0) / t
        s, sign = (left, -1.0) if xi < u_star else (right, 1.0)
        rho, v, p = _side(s, p_star, u_star, xi, sign)
        out[:, k] = rho, v, p, s.energy(rho, p)
    rho, v, p, u = (row.reshape(x.shape) for row in out)
    return rho, v, p, u
