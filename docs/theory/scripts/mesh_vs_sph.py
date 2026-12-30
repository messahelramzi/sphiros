"""One domain discretised by a mesh and by Particles (docs/theory/sph.rst).

Usage:  python3 docs/theory/scripts/mesh_vs_sph.py     -> figures/mesh_vs_sph.svg and .pdf
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.path import Path
from matplotlib.tri import Triangulation

from common import STYLE, save_still

# ---------------------------------------------------------------- parameters
NAME = "mesh_vs_sph"
DX = 0.155  # node / Particle spacing
H = 1.3 * DX  # smoothing length (support 2h)
TARGET = np.array([0.02, -0.02])  # node / Particle i is the one closest to this
SEED = 3


def outline(n):
    """Closed domain boundary, n points evenly spaced along its length."""
    a = np.linspace(0, 2 * np.pi, 2001)
    rad = 1 + 0.10 * np.cos(2 * a + 0.5) + 0.09 * np.sin(3 * a) + 0.03 * np.cos(5 * a)
    P = np.c_[1.12 * rad * np.cos(a), 0.86 * rad * np.sin(a)]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    if n is None:
        return P, s[-1]
    u = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])]


def kernel(r, h):
    """Wendland C2 in 2D, support 2h."""
    q = np.asarray(r) / h
    return 7 / (4 * np.pi * h**2) * np.clip(1 - q / 2, 0, None) ** 4 * (1 + 2 * q)


# ------------------------------------------------------- point distributions
B, length = outline(None)
g = np.linspace(-1.5, 1.5, 260)
S = np.c_[[a.ravel() for a in np.meshgrid(g, g)]].T
S = S[Path(B).contains_points(S)]  # dense samples of the domain
area = len(S) * (g[1] - g[0]) ** 2
rng = np.random.default_rng(SEED)


def relax(n, fixed, steps=80):
    """Evenly spread n points in the domain (Lloyd), around fixed points."""
    P = S[rng.choice(len(S), n, replace=False)]
    for _ in range(steps):
        A = np.r_[P, fixed]
        near = np.argmin(((S[:, None] - A) ** 2).sum(-1), axis=1)
        cnt = np.bincount(near, minlength=len(A))[:n]
        for c in (0, 1):
            tot = np.bincount(near, S[:, c], minlength=len(A))[:n]
            P[:, c] = np.where(cnt > 0, tot / np.maximum(cnt, 1), P[:, c])
    return P


edge = outline(int(round(length / DX)))
particles = relax(int(area / DX**2), np.empty((0, 2)))
inner = relax(int(area / DX**2 - len(edge) / 2), edge)
nodes = np.r_[inner, edge]
tri = Triangulation(*nodes.T)
cen = nodes[tri.triangles].mean(1)
cells = tri.triangles[Path(edge).contains_points(cen)]

im = np.argmin(((inner - TARGET) ** 2).sum(1))  # node i
ip = np.argmin(((particles - TARGET) ** 2).sum(1))  # Particle i
patch = cells[(cells == im).any(1)]  # elements sharing node i
mesh_nb = np.setdiff1d(np.unique(patch), [im])
rp = np.hypot(*(particles - particles[ip]).T)
sph_nb = np.where((rp < 2 * H) & (rp > 0))[0]

# -------------------------------------------------------------------- figure
INK, MUTED, LINE = "#1f2933", "#66717d", "#8d99a5"
FILL, BLUE = "#f4f6f8", "#2b6cb0"
OFILL, ORANGE, ORANGE_D = "#fbd9bf", "#f08a3c", "#c2410c"
blues = LinearSegmentedColormap.from_list("b", ["#ffffff", "#a9cbea"])
plt.rcParams.update({**STYLE, "font.size": 12, "text.color": INK})
fig, axs = plt.subplots(1, 2, figsize=(10, 5.7), facecolor="white")
fig.subplots_adjust(0.01, 0.235, 0.99, 0.90, wspace=0.03)
for ax in axs:
    ax.set(xlim=(-1.42, 1.42), ylim=(-1.0, 1.02), aspect="equal")
    ax.axis("off")


def label_i(ax, p):
    ax.scatter(*p, s=250, c=ORANGE_D, ec=INK, lw=1.6, zorder=8)
    ax.text(*p, "$i$", color="white", fontsize=16, ha="center", va="center", zorder=9)


def callout(ax, text, xy, xytext, color):
    ax.annotate(
        text,
        xy,
        xytext,
        color=color,
        fontsize=12,
        ha="center",
        va="center",
        zorder=10,
        arrowprops=dict(arrowstyle="-", color=color, lw=1.1, shrinkB=2),
    )


# --- mesh
ax = axs[0]
ax.fill(*edge.T, fc=FILL, ec="none", zorder=0)
ax.tripcolor(
    *nodes.T, patch, facecolors=np.ones(len(patch)), zorder=1, lw=0, cmap=matplotlib.colors.ListedColormap([OFILL])
)
ax.triplot(*nodes.T, cells, color=LINE, lw=0.9, zorder=2)
ax.triplot(*nodes.T, patch, color=ORANGE_D, lw=1.6, zorder=3)
ax.plot(*np.r_[edge, edge[:1]].T, color=INK, lw=2.2, zorder=4)
ax.scatter(*nodes.T, s=13, c=MUTED, lw=0, zorder=5)
ax.scatter(*nodes[mesh_nb].T, s=62, c=ORANGE, ec=ORANGE_D, lw=1.2, zorder=6)
label_i(ax, nodes[im])
callout(
    ax, "elements sharing\nnode $i$", nodes[patch[np.argmax(nodes[patch].mean(1)[:, 0])]].mean(0), (1.0, 0.88), ORANGE_D
)

# --- SPH
ax = axs[1]
ax.fill(*B.T, fc=FILL, ec="none", zorder=0)
c = particles[ip]
disc = Circle(c, 2 * H, fc="none", ec=BLUE, lw=1.8, zorder=4)
ax.add_patch(disc)
u = np.linspace(-2 * H, 2 * H, 240)
GX, GY = np.meshgrid(c[0] + u, c[1] + u)
GW = kernel(np.hypot(GX - c[0], GY - c[1]), H)
cs = ax.contourf(GX, GY, GW, levels=np.linspace(1e-9, GW.max(), 13), cmap=blues, zorder=1)
cs.set_clip_path(disc)
ax.plot(*B.T, color=INK, lw=1.4, ls=(0, (5, 4)), zorder=3)
ax.scatter(*particles.T, s=100, c="#c3cad1", ec=LINE, lw=0.8, zorder=5)
ax.scatter(*particles[sph_nb].T, s=100, c=ORANGE, ec=ORANGE_D, lw=1.2, zorder=6)
label_i(ax, c)
a = np.deg2rad(48)
callout(ax, "kernel support\nradius $2h$", c + 2 * H * np.array([np.cos(a), np.sin(a)]), (1.0, 0.88), BLUE)

# --- text
for x, title, eq, note in [
    (
        0.255,
        "Mesh-based",
        r"$f_h(\mathbf{x})=\sum_{j}\,N_j(\mathbf{x})\,f_j$",
        f"Neighbours come from the element connectivity ({len(mesh_nb)} here)",
    ),
    (
        0.745,
        "SPH (meshfree)",
        r"$\langle f\rangle_i=\sum_{j}\,\frac{m_j}{\rho_j}\,f_j\,W(r_{ij},h)$",
        f"Neighbours are the Particles within $2h$ ({len(sph_nb)} here, plus $i$ itself)",
    ),
]:
    fig.text(x, 0.945, title, fontsize=16, ha="center", va="center", weight="bold")
    fig.text(x, 0.155, eq, fontsize=18, ha="center", va="center")
    fig.text(x, 0.04, note, fontsize=12, ha="center", va="center", color=MUTED)

save_still(fig, NAME)
print(len(nodes), "nodes,", len(cells), "elements,", len(particles), "Particles")
