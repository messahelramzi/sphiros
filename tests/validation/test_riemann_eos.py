"""The general-EOS exact Riemann solver against independent solutions:
- for stiffened and ideal gases, riemann.py's closed form (Toro's tests and case 03);
- JWL with A = B = 0 is the ideal gas of γ = 1 + ω;
- for the explosive cases, the jump conditions across each shock and the isentrope across each fan,
  checked from the sampled profile.
"""

import numpy as np
import pytest

import eos_models as m
import riemann
import riemann_eos
from riemann_eos import Side


def _closed(gamma, pinf, rho, v, p):
    return riemann.State(rho, v, p, gamma, pinf)


def _general(gamma, pinf, rho, v, p):
    model = m.StiffenedGas(gamma, pinf)
    return Side(rho, v, model.energy(rho, p), model)


TORO = [
    ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1)),
    ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4)),
    ((1.0, 0.0, 1000.0), (1.0, 0.0, 0.01)),
    ((1.0, 0.0, 0.01), (1.0, 0.0, 100.0)),
    ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.0950)),
]


@pytest.mark.parametrize("left, right", TORO)
def test_reproduces_the_closed_form_for_ideal_gases(left, right):
    p, v = riemann.star(_closed(1.4, 0.0, *left), _closed(1.4, 0.0, *right))
    pg, vg, *_ = riemann_eos.star(_general(1.4, 0.0, *left), _general(1.4, 0.0, *right))
    assert pg == pytest.approx(p, rel=1e-10, abs=1e-12)
    assert vg == pytest.approx(v, rel=1e-9, abs=1e-10)


def _profiles_match(closed, general, x0, t, x, rel):
    expected = riemann.sample(*closed, x0, t, x)
    got = riemann_eos.sample(*general, x0, t, x)
    for e, g, name in zip(expected, got, ("rho", "v", "p", "eint")):
        np.testing.assert_allclose(g, e, rtol=rel, atol=rel * np.max(np.abs(e)), err_msg=name)


def test_reproduces_the_closed_form_profiles_of_sod_and_of_water_air():
    x = np.linspace(0.0, 1.0, 801)
    _profiles_match(
        (_closed(1.4, 0.0, 1.0, 0.0, 1.0), _closed(1.4, 0.0, 0.125, 0.0, 0.1)),
        (_general(1.4, 0.0, 1.0, 0.0, 1.0), _general(1.4, 0.0, 0.125, 0.0, 0.1)),
        0.5,
        0.2,
        x,
        1e-8,
    )
    _profiles_match(
        (_closed(4.4, 6.0e8, 1000.0, 0.0, 1.0e9), _closed(1.4, 0.0, 50.0, 0.0, 1.0e5)),
        (_general(4.4, 6.0e8, 1000.0, 0.0, 1.0e9), _general(1.4, 0.0, 50.0, 0.0, 1.0e5)),
        0.7,
        2.29e-4,
        x,
        1e-8,
    )


def test_jwl_without_its_exponential_terms_is_an_ideal_gas():
    omega = 0.4
    jwl = m.JWL(1.0, 0.0, 0.0, 4.5, 1.1, omega)
    left, right = Side(1.0, 0.0, 2.5, jwl), Side(0.125, 0.0, 2.0, jwl)  # p = ωρe = 1 and 0.1
    x = np.linspace(0.0, 1.0, 401)
    _profiles_match(
        (_closed(1.0 + omega, 0.0, 1.0, 0.0, 1.0), _closed(1.0 + omega, 0.0, 0.125, 0.0, 0.1)),
        (left, right),
        0.5,
        0.2,
        x,
        1e-8,
    )


EXPLOSIONS = {
    "JWL into Tait water": (Side(1.63, 0.0, 4.2181595e10, m.TNT_CGS), Side(1.0, 0.0, 0.0, m.WATER_TAIT_CGS)),
    "JWL into Grüneisen water": (
        Side(1.7, 0.0, 0.08 / 1.7, m.EXPLOSIVE_MBAR),
        Side(1.0, 0.0, 0.0, m.WATER_GRUNEISEN_MBAR),
    ),
    "JWL into air": (
        Side(1.63, 0.0, 4.2181595e10, m.TNT_CGS),
        Side(1.2e-3, 0.0, m.StiffenedGas(1.4).energy(1.2e-3, 1.0e6), m.StiffenedGas(1.4)),
    ),
}


@pytest.mark.parametrize("name", EXPLOSIONS)
def test_the_shock_satisfies_the_jump_conditions(name):
    left, right = EXPLOSIONS[name]
    p_star, v_star, _, wr = riemann_eos.star(left, right)
    assert p_star > right.p, "a shock runs into the right material"
    rho, e = wr.behind(p_star)
    speed = riemann_eos.wave_speeds(left, right)[1]
    # Mass, momentum and energy fluxes are continuous in the shock frame.
    j = right.rho * (right.v - speed)
    assert rho * (v_star - speed) == pytest.approx(j, rel=1e-9)
    assert p_star + j * (v_star - speed) == pytest.approx(right.p + j * (right.v - speed), rel=1e-9)
    h_behind = e + p_star / rho + 0.5 * (v_star - speed) ** 2
    h_ahead = right.e + right.p / right.rho + 0.5 * (right.v - speed) ** 2
    assert h_behind == pytest.approx(h_ahead, rel=1e-8)


@pytest.mark.parametrize("name", EXPLOSIONS)
def test_the_fan_follows_the_isentrope_and_its_characteristics(name):
    left, right = EXPLOSIONS[name]
    p_star, v_star, *_ = riemann_eos.star(left, right)
    assert p_star < left.p, "a rarefaction runs into the explosive"
    head, tail = left.v - left.c, v_star - left.model.c(*riemann_eos.Wave(left).behind(p_star))
    t = 1.0
    xi = np.linspace(head, tail, 801)[1:-1]
    rho, v, p, e = riemann_eos.sample(left, right, 0.0, t, xi * t)
    for k in range(xi.size):  # each point lies on the characteristic through the origin
        assert v[k] - left.model.c(rho[k], e[k]) == pytest.approx(xi[k], rel=1e-7, abs=1e-9 * abs(head))
    # de = (p/ρ²) dρ along the fan, by the trapezoidal rule between neighbouring samples.
    de = np.diff(e)
    rule = 0.5 * (p[1:] / rho[1:] ** 2 + p[:-1] / rho[:-1] ** 2) * np.diff(rho)
    np.testing.assert_allclose(de, rule, rtol=1e-4, atol=1e-6 * abs(left.e) + 1e-12)
    # v + ∫ c/ρ dρ is constant: dv = −(c/ρ) dρ.
    c = np.array([left.model.c(r, ee) for r, ee in zip(rho, e)])
    np.testing.assert_allclose(
        np.diff(v), -0.5 * (c[1:] / rho[1:] + c[:-1] / rho[:-1]) * np.diff(rho), rtol=1e-4, atol=1e-9 * abs(head)
    )
