#!/usr/bin/env python3
# Reference values for tests/spatial_solvers/rates.cpp (TwoParticles*): run with python3.
# An independent transcription of the rate equations (docs/theory/equations.rst; the three discretisations) for two Particles with the cubic spline, eta = 1.2,
# IdealGas gamma = 1.4 and the default Price/Zisis coefficients. viscosity = 'radial' (the default)
# projects the momentum dissipation on r_ij, v_r r^; 'full' uses the full v_ij.
from math import sqrt, pi


def case(D, x, v, m, rho, u, part, conductivity_across_parts=True, viscosity="radial", disc="number_density"):
    sig = {1: 2 / 3, 2: 10 / (7 * pi), 3: 1 / pi}[D]
    f = lambda q: max(2 - q, 0) ** 3 / 4 - max(1 - q, 0) ** 3
    fp = lambda q: -0.75 * max(2 - q, 0) ** 2 + 3 * max(1 - q, 0) ** 2
    F = lambda r, h: sig / h ** (D + 1) * fp(r / h) / r  # grad W = F * x_ij
    dWdh = lambda r, h: -sig / h ** (D + 1) * (D * f(r / h) + (r / h) * fp(r / h))
    dot = lambda a, b: sum(p * q for p, q in zip(a, b))
    eta, gam = 1.2, 1.4
    ar, br, av, bv, au, bu = 0.5, 1.0, 1.0, 2.0, 0.5, 1.0
    h = [eta * (m[i] / rho[i]) ** (1 / D) for i in range(2)]
    p = [(gam - 1) * rho[i] * u[i] for i in range(2)]
    c = [sqrt(gam * p[i] / rho[i]) for i in range(2)]
    r = sqrt(dot([a - b for a, b in zip(x[0], x[1])], [a - b for a, b in zip(x[0], x[1])]))
    # Omega's mass factor m_*: m_i for number_density, m_j otherwise (the self term has m_i either way).
    m_star = lambda i, j: m[i] if disc == "number_density" else m[j]
    Om = [1 + h[i] / (D * rho[i]) * (m[i] * dWdh(0, h[i]) + m_star(i, 1 - i) * dWdh(r, h[i])) for i in range(2)]
    out = []
    for i in range(2):
        j = 1 - i
        xij = [a - b for a, b in zip(x[i], x[j])]
        vij = [a - b for a, b in zip(v[i], v[j])]
        Vj = m[j] / rho[j]
        if disc == "number_density":
            drc = m[i] / Om[i] * dot(vij, xij) * F(r, h[i])
            Ai = p[i] * (m[i] / rho[i]) ** 2 / Om[i]
            Aj = p[j] * (m[j] / rho[j]) ** 2 / Om[j]
            dv = [-(Ai * F(r, h[i]) + Aj * F(r, h[j])) * xk / m[i] for xk in xij]
        elif disc == "mass":
            drc = m[j] * dot(vij, xij) * F(r, h[i]) / Om[i]
            dv = [
                -m[j] * (p[i] / (Om[i] * rho[i] ** 2) * F(r, h[i]) + p[j] / (Om[j] * rho[j] ** 2) * F(r, h[j])) * xk
                for xk in xij
            ]
        else:  # volume
            drc = rho[i] / Om[i] * Vj * dot(vij, xij) * F(r, h[i])
            dv = [-Vj * (p[i] / Om[i] * F(r, h[i]) + p[j] / Om[j] * F(r, h[j])) * xk / rho[i] for xk in xij]
        du = p[i] / rho[i] ** 2 * drc  # PdV before density diffusion
        vr = dot(vij, xij) / r
        rb = 0.5 * (rho[i] + rho[j])
        Fh = 0.5 * (F(r, h[i]) + F(r, h[j])) * r
        vs = lambda b: sqrt(c[i] ** 2 + b * vr**2) + sqrt(c[j] ** 2 + b * vr**2) - vr
        drd = 0
        if dot(vij, xij) < 0:
            drd = m[j] / rb * ar * (p[i] - p[j]) / vs(br) * Fh
            visc = vij if viscosity == "full" else [vr * xk / r for xk in xij]
            dv = [d + m[j] / rb * av * vs(bv) * vk * Fh for d, vk in zip(dv, visc)]
            a_u = au if (conductivity_across_parts or part[i] == part[j]) else 0
            du -= m[j] / rb * (0.5 * av * vs(bv) * vr**2 - a_u * vs(bu) * (u[i] - u[j])) * Fh
        out.append(
            dict(h=h[i], omega=Om[i], drhodt=drc + drd, dvdt=dv, deintdt=du, h_over_vsig=h[i] / max(2 * c[i], vs(bv)))
        )
    return out


def show(name, out):
    print(name)
    for i, o in enumerate(out):
        print(f"  {i}: " + ", ".join(f"{k}={o[k]!r}" for k in o))
    print("  min h/vsig", repr(min(o["h_over_vsig"] for o in out)))


show("1D", case(1, [[0.0], [1.0]], [[1.0], [-1.0]], [1.0, 0.8], [1.0, 1.25], [2.5, 2.4], [0, 0]))
show(
    "1D, Parts 0 and 1, conductivity_across_parts = false",
    case(1, [[0.0], [1.0]], [[1.0], [-1.0]], [1.0, 0.8], [1.0, 1.25], [2.5, 2.4], [0, 1], False),
)
show(
    "2D, full viscosity",
    case(
        2,
        [[0.0, 0.0], [0.6, 0.3]],
        [[0.5, 0.2], [-0.4, 0.7]],
        [1.0, 0.8],
        [1.0, 1.25],
        [2.5, 2.4],
        [0, 0],
        viscosity="full",
    ),
)
show("2D", case(2, [[0.0, 0.0], [0.6, 0.3]], [[0.5, 0.2], [-0.4, 0.7]], [1.0, 0.8], [1.0, 1.25], [2.5, 2.4], [0, 0]))
show(
    "1D, receding (no dissipation)",
    case(1, [[0.0], [1.0]], [[-1.0], [1.0]], [1.0, 0.8], [1.0, 1.25], [2.5, 2.4], [0, 0]),
)
for disc in ("mass", "volume"):
    show(
        f"1D, {disc}", case(1, [[0.0], [1.0]], [[1.0], [-1.0]], [1.0, 0.8], [1.0, 1.25], [2.5, 2.4], [0, 0], disc=disc)
    )
    show(
        f"2D, {disc}",
        case(
            2,
            [[0.0, 0.0], [0.6, 0.3]],
            [[0.5, 0.2], [-0.4, 0.7]],
            [1.0, 0.8],
            [1.0, 1.25],
            [2.5, 2.4],
            [0, 0],
            disc=disc,
        ),
    )
    show(
        f"2D, {disc}, full viscosity",
        case(
            2,
            [[0.0, 0.0], [0.6, 0.3]],
            [[0.5, 0.2], [-0.4, 0.7]],
            [1.0, 0.8],
            [1.0, 1.25],
            [2.5, 2.4],
            [0, 0],
            viscosity="full",
            disc=disc,
        ),
    )
