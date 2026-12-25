"""The exact Sedov–Taylor solution (spec §12, build ticket 14), against independent values: the energy
constant α of Kamm & Timmes ("On efficient generation of numerically robust Sedov solutions", LA-UR-07-2849,
2007, table 2), the swept-mass identity, and the strong-shock jump conditions."""
import math

import numpy as np
import pytest

from sedov import Sedov


@pytest.mark.parametrize("nu, alpha", [(2, 0.9840), (3, 0.8511)])
def test_the_energy_constant_matches_kamm_and_timmes(nu, alpha):
    # γ = 1.4: cylindrical α = 0.9840 (ξ₀ = 1.0040), spherical α = 0.8511 (ξ₀ = 1.0328).
    assert Sedov(gamma=1.4, nu=nu).alpha == pytest.approx(alpha, abs=5e-4)


@pytest.mark.parametrize("nu", [1, 2, 3])
@pytest.mark.parametrize("gamma", [1.4, 5.0 / 3.0])
def test_all_the_swept_mass_is_inside_the_shock(nu, gamma):
    # Mass conservation: ν ∫₀¹ (ρ/ρ₀) λ^{ν−1} dλ = 1, the initial density inside the shock radius.
    s = Sedov(gamma=gamma, nu=nu)
    lam = np.linspace(0.0, 1.0, 20001)
    g = np.array([s.profile(l)[0] for l in lam])
    assert nu * np.trapezoid(g * lam ** (nu - 1), lam) == pytest.approx(1.0, abs=2e-3)


def test_behind_the_shock_are_the_strong_shock_values():
    # Strong shock into gas at rest: ρ = ρ₀(γ+1)/(γ−1), v = 2D/(γ+1), p = 2ρ₀D²/(γ+1), D = dr_s/dt.
    gamma, rho0, energy, t = 1.4, 2.0, 3.0, 0.5
    s = Sedov(gamma=gamma, nu=2, rho0=rho0, energy=energy)
    r_s = (energy / (s.alpha * rho0)) ** 0.25 * math.sqrt(t)  # r_s ∝ t^{2/(ν+2)}
    D = 0.5 * r_s / t
    rho, v, p, _ = s.sample(np.array([r_s * (1 - 1e-9), r_s * (1 + 1e-9)]), t)
    assert rho[0] == pytest.approx(rho0 * 6.0, rel=1e-6)
    assert v[0] == pytest.approx(2 * D / 2.4, rel=1e-6)
    assert p[0] == pytest.approx(2 * rho0 * D**2 / 2.4, rel=1e-6)
    assert (rho[1], v[1]) == (rho0, 0.0)


def test_ahead_of_the_shock_is_the_ambient_gas_and_inside_the_pressure_stays_finite():
    s = Sedov(gamma=1.4, nu=2, p0=1e-5)
    rho, v, p, u = s.sample(np.array([0.0, 1e-4, 0.3, 2.0]), 0.25)
    assert (rho[3], v[3], p[3]) == (1.0, 0.0, 1e-5)
    assert u[3] == pytest.approx(1e-5 / 0.4)
    # The centre: ρ → 0, v → 0, p → a finite plateau (0.37 p_shock for γ = 1.4, ν = 2).
    assert rho[0] == 0.0 and v[0] == 0.0
    assert 0.0 < p[0] < p[2] and np.isfinite(p).all()
