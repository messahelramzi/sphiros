"""The exact Riemann solver against published values: Toro's five ideal-gas tests (Table 4.2, γ = 1.4)
and the water–air shock tube of case 03, against the star pressure and wave positions of an independent
exact solution."""
import numpy as np
import pytest

from riemann import State, sample, star

TORO = [  # left (ρ, u, p), right (ρ, u, p), p*, u*
    ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.30313, 0.92745),
    ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.00189, 0.0),
    ((1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 460.894, 19.5975),
    ((1.0, 0.0, 0.01), (1.0, 0.0, 100.0), 46.0950, -6.19633),
    ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.0950), 1691.64, 8.68975),
]


@pytest.mark.parametrize("left, right, p_star, u_star", TORO)
def test_toro_star_states(left, right, p_star, u_star):
    p, u = star(State(*left, 1.4), State(*right, 1.4))
    assert p == pytest.approx(p_star, rel=5e-5, abs=1e-5)
    assert u == pytest.approx(u_star, rel=5e-5, abs=1e-5)


def test_sod_star_densities_and_wave_positions():
    left, right = State(1.0, 0.0, 1.0, 1.4), State(0.125, 0.0, 0.1, 1.4)
    t = 0.25  # Toro's Figure 4.7, interface at 0.5
    eps = 1e-6
    rho_l, *_ = sample(left, right, 0.5, t, [0.5 + 0.92745 * t - eps])
    rho_r, *_ = sample(left, right, 0.5, t, [0.5 + 0.92745 * t + eps])
    assert rho_l[0] == pytest.approx(0.42632, rel=5e-5)
    assert rho_r[0] == pytest.approx(0.26557, rel=5e-5)
    # The undisturbed states beyond the rarefaction head and the shock.
    rho, v, p, eint = sample(left, right, 0.5, t, [0.5 - 1.2 * t, 0.5 + 1.8 * t])
    assert rho.tolist() == [1.0, 0.125] and v.tolist() == [0.0, 0.0] and p.tolist() == [1.0, 0.1]
    assert eint[0] == pytest.approx(1.0 / (0.4 * 1.0)) and eint[1] == pytest.approx(0.1 / (0.4 * 0.125))


def test_the_fan_is_isentropic_and_continuous():
    left, right = State(1.0, 0.0, 1.0, 1.4), State(0.125, 0.0, 0.1, 1.4)
    x = np.linspace(0.5 - 1.18 * 0.2, 0.5 - 0.07 * 0.2, 200)  # inside the left fan at t = 0.2
    rho, v, p, _ = sample(left, right, 0.5, 0.2, x)
    assert np.allclose(p / rho ** 1.4, 1.0, rtol=1e-12)
    assert np.all(np.diff(rho) < 0) and np.all(np.diff(v) > 0)


def test_water_air_matches_the_reference_exact_profile():
    water = State(1000.0, 0.0, 1.0e9, 4.4, 6.0e8)
    air = State(50.0, 0.0, 1.0e5, 1.4, 0.0)
    p, u = star(water, air)
    assert p == pytest.approx(1.4191e7, rel=5e-5)
    t, x0 = 2.29e-4, 0.7
    # Reference wave positions: rarefaction head and tail, contact, shock.
    assert x0 - water.c * t == pytest.approx(0.0923943, abs=2e-6)
    assert x0 + u * t == pytest.approx(0.810518, abs=2e-6)
    rho, v, pr, e = sample(water, air, x0, t, [0.833719 - 1e-6, 0.833719 + 1e-6])
    assert pr[0] == pytest.approx(1.4191e7, rel=5e-5) and pr[1] == pytest.approx(1.0e5)
    _, _, p_tail, _ = sample(water, air, x0, t, [0.390792 + 1e-6, 0.390792 - 1e-3])
    assert p_tail[0] == pytest.approx(1.4191e7, rel=5e-5) and p_tail[1] > 1.4191e7
    # Each side keeps its own EOS: eint = (p + γ p∞) / ((γ − 1) ρ).
    assert e[0] == pytest.approx((pr[0]) / (0.4 * rho[0]))


def test_stiffened_gas_reduces_to_the_ideal_gas_when_pinf_is_zero():
    a = star(State(1.0, 0.0, 1.0, 1.4, 0.0), State(0.125, 0.0, 0.1, 1.4, 0.0))
    b = star(State(1.0, 0.0, 1.0, 1.4), State(0.125, 0.0, 0.1, 1.4))
    assert a == b


CASES = {  # name: left, right
    "sod": (State(1.0, 0.0, 1.0, 1.4), State(0.125, 0.0, 0.1, 1.4)),
    "toro_123": (State(1.0, -2.0, 0.4, 1.4), State(1.0, 2.0, 0.4, 1.4)),
    "water_water": (State(1.0, 0.0, 1000.0, 7.15, 3309.0), State(1.0, 0.0, 1.0, 7.15, 3309.0)),
    "water_air": (State(1000.0, 0.0, 1.0e9, 4.4, 6.0e8), State(50.0, 0.0, 1.0e5, 1.4, 0.0)),
}


def _jump(left, right, xi):
    """The sampled states just left and right of ξ = x/t (x0 = 0, t = 1)."""
    eps = 1e-10 * max(1.0, abs(xi))
    a = [q[0] for q in sample(left, right, 0.0, 1.0, [xi - eps])]
    b = [q[0] for q in sample(left, right, 0.0, 1.0, [xi + eps])]
    return a, b


@pytest.mark.parametrize("name", ["sod", "water_water", "water_air"])
def test_the_right_shock_satisfies_rankine_hugoniot(name):
    # Independent of the solver's shock formulas: the speed comes from mass conservation across the
    # jump, then momentum and energy must balance in the shock frame.
    left, right = CASES[name]
    p_star, u_star = star(left, right)
    probe = np.linspace(u_star + 1e-6 * (1 + abs(u_star)), u_star + 10 * right.c, 200001)
    rho = sample(left, right, 0.0, 1.0, probe)[0]
    k = int(np.argmax(np.abs(np.diff(rho))))
    lo, hi = probe[k], probe[k + 1]  # the jump is between: bisect onto it
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if sample(left, right, 0.0, 1.0, [mid])[0][0] != right.rho else (lo, mid)
    s_guess = 0.5 * (lo + hi)
    (rb, vb, pb, eb), (ra, va, pa, ea) = _jump(left, right, s_guess)
    assert pb == pytest.approx(p_star) and pa == pytest.approx(right.p)
    s = (rb * vb - ra * va) / (rb - ra)
    assert s == pytest.approx(s_guess, rel=1e-4)
    assert rb * (vb - s) ** 2 + pb == pytest.approx(ra * (va - s) ** 2 + pa, rel=1e-9)
    assert eb + pb / rb + 0.5 * (vb - s) ** 2 == pytest.approx(ea + pa / ra + 0.5 * (va - s) ** 2, rel=1e-9)


@pytest.mark.parametrize("name", ["sod", "toro_123", "water_air"])
def test_the_left_fan_joins_its_neighbours_continuously(name):
    left, right = CASES[name]
    p_star, u_star = star(left, right)
    g, pb, pbk = left.gamma, p_star + left.pinf, left.p + left.pinf
    c_star = left.c * (pb / pbk) ** ((g - 1) / (2 * g))
    for xi in (left.v - left.c, u_star - c_star):  # head, tail
        a, b = _jump(left, right, xi)
        assert a == pytest.approx(b, rel=1e-6, abs=1e-6 * left.c), (name, xi, a, b)


def test_the_right_fan_joins_its_neighbours_continuously():
    left, right = CASES["toro_123"]
    p_star, u_star = star(left, right)
    c_star = right.c * (p_star / right.p) ** (0.4 / 2.8)
    for xi in (right.v + right.c, u_star + c_star):
        a, b = _jump(left, right, xi)
        assert a == pytest.approx(b, rel=1e-6, abs=1e-9), (xi, a, b)


def test_a_vacuum_generating_pair_is_refused():
    with pytest.raises(ValueError):
        star(State(1.0, -20.0, 0.4, 1.4), State(1.0, 20.0, 0.4, 1.4))
