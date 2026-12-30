"""Exact Sedov–Taylor blast wave: a point energy E released at t = 0 into a
gas of density ρ₀ at rest (p₀ → 0), in ν = 1, 2, 3 dimensions (planar, cylindrical, spherical).

The flow is self-similar in λ = r / r_s(t), with r_s = (E / (α ρ₀))^{1/(ν+2)} t^{2/(ν+2)} and the shock
speed D = δ r_s / t, δ = 2 / (ν + 2). Writing v = D f(λ), ρ = ρ₀ g(λ), p = ρ₀ D² h(λ), the Euler
equations (mass, momentum, and entropy along particle paths) become, with a = (ν − 1) f / λ,

    f' = [γ h a / g + 2 (δ − 1) h / (δ g) − (δ − 1) f (f − λ) / δ] / [(f − λ)² − γ h / g]
    g' = −g (f' + a) / (f − λ)
    h' = −h [γ (f' + a) + 2 (δ − 1) / δ] / (f − λ),

integrated inward from the strong-shock jump at λ = 1: f = 2/(γ+1), g = (γ+1)/(γ−1), h = 2/(γ+1).
The energy E = σ_ν ρ₀ D² r_s^ν ∫₀¹ (g f² / 2 + h / (γ − 1)) λ^{ν−1} dλ fixes α = σ_ν δ² ∫…,
with σ = 2, 2π, 4π. Near the centre f → λ/γ, g → 0 and h → a finite plateau.
"""

import math

import numpy as np

SIGMA = {1: 2.0, 2: 2.0 * math.pi, 3: 4.0 * math.pi}


class Sedov:
    def __init__(self, gamma, nu, rho0=1.0, energy=1.0, p0=0.0, steps=20000, lambda_min=1e-4):
        self.gamma, self.nu, self.rho0, self.energy, self.p0 = gamma, nu, rho0, energy, p0
        self.delta = 2.0 / (nu + 2)
        lam, y = self._integrate(steps, lambda_min)
        # Ascending λ, with the centre appended: f = 0, g = 0, h = its plateau.
        self._lam = np.concatenate([[0.0], lam[::-1]])
        self._f = np.concatenate([[0.0], y[::-1, 0]])
        self._g = np.concatenate([[0.0], y[::-1, 1]])
        self._h = np.concatenate([[y[-1, 2]], y[::-1, 2]])
        integrand = (0.5 * self._g * self._f**2 + self._h / (gamma - 1.0)) * self._lam ** (nu - 1)
        self.alpha = SIGMA[nu] * self.delta**2 * float(np.trapezoid(integrand, self._lam))

    def _rates(self, lam, y):
        f, g, h = y
        gamma, d, nu = self.gamma, self.delta, self.nu
        a = (nu - 1) * f / lam
        w = f - lam
        fp = (gamma * h * a / g + 2.0 * (d - 1.0) * h / (d * g) - (d - 1.0) * f * w / d) / (w * w - gamma * h / g)
        gp = -g * (fp + a) / w
        hp = -h * (gamma * (fp + a) + 2.0 * (d - 1.0) / d) / w
        return np.array([fp, gp, hp])

    def _integrate(self, steps, lambda_min):
        gamma = self.gamma
        y = np.array([2.0 / (gamma + 1.0), (gamma + 1.0) / (gamma - 1.0), 2.0 / (gamma + 1.0)])
        lam = np.linspace(1.0, lambda_min, steps + 1)
        out = np.empty((steps + 1, 3))
        out[0] = y
        for k in range(steps):  # classical RK4, step −Δλ
            l, s = lam[k], lam[k + 1] - lam[k]
            k1 = self._rates(l, y)
            k2 = self._rates(l + s / 2, y + s / 2 * k1)
            k3 = self._rates(l + s / 2, y + s / 2 * k2)
            k4 = self._rates(l + s, y + s * k3)
            y = y + s / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out[k + 1] = y
        return lam, out

    def profile(self, lam):
        """(ρ/ρ₀, v/D, p/(ρ₀D²)) at λ ≤ 1."""
        return (
            float(np.interp(lam, self._lam, self._g)),
            float(np.interp(lam, self._lam, self._f)),
            float(np.interp(lam, self._lam, self._h)),
        )

    def shock_radius(self, t):
        return (self.energy / (self.alpha * self.rho0)) ** (1.0 / (self.nu + 2)) * t ** (2.0 / (self.nu + 2))

    def sample(self, r, t):
        """ρ, radial v, p and eint = p / ((γ − 1) ρ) at radii r (an array) and time t > 0. Ahead of the shock
        the gas is at rest at ρ₀, p₀; behind it the exact solution for p₀ = 0. eint is +∞ at the centre."""
        r = np.asarray(r, dtype=float)
        r_s = self.shock_radius(t)
        D = self.delta * r_s / t
        lam = r / r_s
        inside = lam < 1.0
        rho = np.where(inside, self.rho0 * np.interp(lam, self._lam, self._g), self.rho0)
        v = np.where(inside, D * np.interp(lam, self._lam, self._f), 0.0)
        p = np.where(inside, self.rho0 * D**2 * np.interp(lam, self._lam, self._h), self.p0)
        with np.errstate(divide="ignore"):
            eint = np.where(rho > 0, p / ((self.gamma - 1.0) * np.where(rho > 0, rho, 1.0)), np.inf)
        return rho, v, p, eint
