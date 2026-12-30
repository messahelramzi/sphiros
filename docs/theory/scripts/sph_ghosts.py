"""Animate mirror Ghost Particles at a flat wall: free slip, then no slip.

    x_g = x_j - 2 d_j n
    free slip:        v_g = v_j - 2 (v_j . n) n
    stick (no slip):  v_g = 2 v_w - v_j          (wall at rest here: v_w = 0)

For docs/theory/parallel.rst; the rules are those of src/ghosts/mirror_ghosts.hpp.

Usage:  python3 docs/theory/scripts/sph_ghosts.py
            -> _static/sph_ghosts.mp4 (needs ffmpeg), figures/sph_ghosts_{slip,stick}.svg and .pdf
        python3 docs/theory/scripts/sph_ghosts.py --preview
            -> a few still frames in the current directory
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Polygon

from common import STYLE, save_still, save_video

# ---------------------------------------------------------------- parameters
NAME = "sph_ghosts"
DX, H = 0.1, 0.13  # Particle spacing, smoothing length (support 2h)
JITTER, SEED = 0.18, 7
FPS, DPI = 20, 100
# phase durations: cloud, support, read, mirror, read, slip, stick, fade
DUR = [1.0, 1.2, 1.6, 1.6, 1.6, 4.6, 4.8, 0.6]


def kernel(r, h):
    """Wendland C2 in 2D, support 2h."""
    q = np.asarray(r) / h
    return 7 / (4 * np.pi * h**2) * np.clip(1 - q / 2, 0, None) ** 4 * (1 + 2 * q)


def velocity(x, y):
    """Fluid velocity: (tangential, normal). The wall is y = 0, normal n = +y."""
    return 0.75 + 0.5 * y + 0.12 * np.sin(5 * x), -0.45 + 0.25 * np.sin(4 * x)


# ----------------------------------------------------------------------- SPH
rng = np.random.default_rng(SEED)
nx = 21
gx, gy = np.meshgrid((np.arange(nx) - nx // 2) * DX, (np.arange(12) + 0.5) * DX)
X, Y = gx.ravel(), gy.ravel()
i = nx // 2  # Particle i: first row, x = 0
jit = rng.uniform(-JITTER, JITTER, (2, X.size)) * DX
jit[:, i] = 0
X, Y = X + jit[0], Y + jit[1]
U, V = velocity(X, Y)
gh = np.where(Y < 2 * H)[0]  # Particles that need a ghost
m = DX**2  # rho_0 = 1
XA, YA = np.r_[X, X[gh]], np.r_[Y, -Y[gh]]
rho = (m * kernel(np.hypot(X[:, None] - XA, Y[:, None] - YA), H)).sum(1)
vol = m / rho
rf = np.hypot(X - X[i], Y - Y[i])
rg = np.hypot(X[gh] - X[i], -Y[gh] - Y[i])
S_fluid = (vol * kernel(rf, H)).sum()  # sum_j V_j W_ij, fluid only
S_ghost = (vol[gh] * kernel(rg, H)).sum()

yp = np.linspace(0, 3 * H, 80)  # interpolated v_t(n) at x = x_i
P_f = (kernel(np.hypot(X[i] - X, yp[:, None] - Y), H) * vol * U).sum(1)
P_g = (kernel(np.hypot(X[i] - X[gh], yp[:, None] + Y[gh]), H) * vol[gh] * U[gh]).sum(1)

# -------------------------------------------------------------------- figure
INK, MUTED = "#1f2933", "#66717d"
FLUID, FLUID_D, GHOST, GHOST_D = "#8fb8de", "#1d4e89", "#fde3cf", "#c2410c"
WALLBG, MISS = "#eef0f2", "#f3b8b0"
blues = LinearSegmentedColormap.from_list("b", ["#ffffff", "#b9d5ef"])
plt.rcParams.update(
    {
        **STYLE,
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig = plt.figure(figsize=(10, 6), dpi=DPI, facecolor="white")
XL, YL = (-0.42, 0.42), (-0.34, 0.50)
GX, GY = np.meshgrid(np.linspace(-0.3, 0.3, 260), np.linspace(-0.3, 0.35, 260))
GW = kernel(np.hypot(GX - X[i], GY - Y[i]), H)
AS = 0.068  # arrow length per unit velocity
T = np.cumsum([0] + DUR)
TOTAL = T[-1]


def ease(t):
    u = np.clip(t, 0, 1)
    return u * u * (3 - 2 * u)


def quiver(ax, x, y, u, v, c, a, z, w=0.0052):
    ax.quiver(
        x,
        y,
        u,
        v,
        angles="xy",
        scale_units="xy",
        scale=1,
        color=c,
        alpha=a,
        width=w,
        headwidth=4,
        headlength=4.5,
        headaxislength=4,
        zorder=z,
        minlength=0,
    )


def draw(t):
    fig.clear()
    out = 1 - ease((t - T[7]) / DUR[7])
    grow = ease((t - T[1]) / DUR[1])
    mir = ease((t - T[3]) / DUR[3])
    vf = ease((t - T[5]) / 0.7) * out  # fluid arrows
    vg = ease((t - T[5] - 0.8) / 0.8) * out  # ghost arrows
    stick = ease((t - T[6]) / 1.2)
    st = 1 - 2 * stick  # sign of the ghost v_t
    vis_g = float(t >= T[3]) * out

    # equation and caption
    if t < T[3]:
        eq = r"$\sum_{j}\,V_j\,W(r_{ij},h)\;<\;1$"
        cap = "Particle $i$ is close to a wall" if t < T[1] else "Part of the support has no Particles"
    elif t < T[5]:
        eq = r"$\mathbf{x}_{g}\;=\;\mathbf{x}_j\,-\,2\,d_j\,\mathbf{n}$"
        cap = "Mirror every Particle within $2h$ of the wall"
    elif t < T[6]:
        eq = r"$\mathbf{v}_{g}\;=\;\mathbf{v}_j\,-\,2\,(\mathbf{v}_j\cdot\mathbf{n})\,\mathbf{n}$"
        cap = "Free slip: reverse only the normal velocity"
    else:
        eq = r"$\mathbf{v}_{g}\;=\;2\,\mathbf{v}_w\,-\,\mathbf{v}_j$"
        cap = r"Stick (no slip): reverse both components ($\mathbf{v}_w=0$)"
    fig.text(0.03, 0.925, eq, fontsize=21, va="center", alpha=out)
    fig.text(0.97, 0.925, cap, fontsize=12, ha="right", va="center", color=MUTED, alpha=out)

    # --- particles
    ax = fig.add_axes([0.03, 0.03, 0.48, 0.80])
    ax.set(xlim=XL, ylim=YL, aspect="equal")
    ax.axis("off")
    ax.fill_between(XL, YL[0], 0, color=WALLBG, lw=0, zorder=0)
    ax.plot(XL, [0, 0], color=INK, lw=2.6, zorder=3)
    ax.text(XL[1] - 0.01, YL[0] + 0.012, "wall", ha="right", va="bottom", fontsize=11, color=MUTED)
    ax.text(
        XL[0] + 0.01,
        YL[1] - 0.005,
        "fluid",
        va="top",
        fontsize=11,
        color=FLUID_D,
        zorder=9,
        bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=0.85),
    )
    if vis_g:
        ax.text(XL[0] + 0.01, YL[0] + 0.012, "ghosts", va="bottom", fontsize=11, color=GHOST_D, alpha=mir * out)
    R = 2 * H * grow
    if grow > 0:
        disc = Circle((X[i], Y[i]), R, fc="none", ec="#2b6cb0", lw=1.8, alpha=out, zorder=4)
        ax.add_patch(disc)
        im = ax.contourf(GX, GY, GW, levels=np.linspace(1e-9, GW.max(), 13), cmap=blues, alpha=out, zorder=1)
        im.set_clip_path(disc)
        if R > Y[i] and mir < 1:
            a0 = np.arcsin(-Y[i] / R)
            a = np.linspace(np.pi - a0, 2 * np.pi + a0, 80)
            ax.add_patch(
                Polygon(np.c_[X[i] + R * np.cos(a), Y[i] + R * np.sin(a)], fc=MISS, ec="none", alpha=1 - mir, zorder=2)
            )
            if grow > 0.95 and mir < 0.3:
                ax.text(
                    X[i],
                    -0.105,
                    "missing\nsupport",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="#8f1d14",
                    alpha=1 - mir / 0.3,
                    zorder=6,
                )
    on = (abs(X) < XL[1] - 0.015) & (Y < YL[1] - 0.015)
    ax.scatter(X[on], Y[on], s=80, c=FLUID, ec=FLUID_D, lw=1, zorder=5)
    if vis_g:
        g = gh[on[gh]]
        yg = Y[g] * (1 - 2 * mir)
        ax.scatter(X[g], yg, s=80, c=GHOST, ec=GHOST_D, lw=1.2, alpha=out, zorder=5)
        ax.plot([X[i]] * 2, [Y[i], Y[i] * (1 - 2 * mir)], color=GHOST_D, lw=1.4, ls=(0, (2, 2)), alpha=out, zorder=4)
        ax.scatter(X[i], Y[i] * (1 - 2 * mir), s=300, c=GHOST, ec=GHOST_D, lw=2, alpha=out, zorder=7)
        if mir > 0.6:
            ax.text(
                X[i], -Y[i] - 0.002, "$i'$", fontsize=16, ha="center", va="center", color=GHOST_D, alpha=out, zorder=8
            )
        if vg > 0:
            quiver(ax, X[g], yg, U[g] * AS * st * vg, -V[g] * AS * vg, GHOST_D, out, 6)
    if vf > 0:
        quiver(ax, X[on], Y[on], U[on] * AS * vf, V[on] * AS * vf, FLUID_D, out, 6)
    ax.scatter(X[i], Y[i], s=300, c=FLUID, ec=INK, lw=2, zorder=7)
    ax.text(X[i], Y[i], "$i$", fontsize=17, ha="center", va="center", zorder=8)

    # --- kernel sum bar
    ab = fig.add_axes([0.61, 0.755, 0.36, 0.045])
    ab.set(xlim=(0, 1.15), ylim=(0, 1), yticks=[], xticks=[0, 0.5, 1])
    ab.spines["left"].set_visible(False)
    ab.set_title(r"Kernel sum at $i$:  $\Sigma_j\,V_j W_{ij}$", loc="left", fontsize=11.5)
    ab.barh(0.5, S_fluid * grow, height=0.8, color=FLUID, alpha=out)
    ab.barh(0.5, S_ghost * mir, left=S_fluid, height=0.8, color="#f08a3c", alpha=out)
    ab.axvline(1, color=INK, lw=1.2, ls=(0, (4, 3)))
    if grow > 0.95:
        val = S_fluid + S_ghost * mir
        fig.text(0.97, 0.812, f"{val:.2f}", ha="right", fontsize=12.5, alpha=out, color=GHOST_D if mir > 0 else FLUID_D)

    # --- one pair, components
    ac = fig.add_axes([0.61, 0.425, 0.36, 0.225])
    ac.set(xlim=(0, 3.6), ylim=(-1.125, 1.125), xticks=[], yticks=[])
    for s in ac.spines.values():
        s.set_visible(False)
    ac.set_title("Velocity of $i$ and its ghost $i'$", loc="left", fontsize=11.5)
    ac.fill_between([0, 3.6], -1.125, 0, color=WALLBG, lw=0, zorder=0)
    ac.plot([0, 3.6], [0, 0], color=INK, lw=2.2, zorder=1)
    x0, y0, k = 1.15, 0.82, 1.15
    ut, un = U[i] * k, V[i] * k
    for sgn, a, tt, nn, c, fc, lab in [
        (1, vf, ut, un, FLUID_D, FLUID, "$i$"),
        (-1, vg, ut * st, -un, GHOST_D, GHOST, "$i'$"),
    ]:
        if a <= 0:
            continue
        ac.plot([x0, x0 + tt * a], [sgn * y0] * 2, color=c, lw=1.5, ls=(0, (2, 2)), alpha=out)
        ac.plot([x0 + tt * a] * 2, [sgn * y0, sgn * y0 + nn * a], color=c, lw=1.5, ls=(0, (2, 2)), alpha=out)
        quiver(ac, [x0], [sgn * y0], [tt * a], [nn * a], c, out, 4, 0.009)
        ac.scatter(x0, sgn * y0, s=210, c=fc, ec=c, lw=1.6, zorder=5, alpha=min(a, out))
        ac.text(x0, sgn * y0, lab, fontsize=13, ha="center", va="center", zorder=6, alpha=min(a, out))
    if vg > 0:
        kw = dict(fontsize=11.5, va="center", alpha=vg)
        ac.text(2.38, 0.72, r"$v_n$: reversed", color=GHOST_D, **kw)
        same = stick < 0.5
        ac.text(
            2.38, 0.34, r"$v_t$: " + ("unchanged" if same else "reversed"), color=FLUID_D if same else GHOST_D, **kw
        )

    # --- tangential velocity profile
    ap = fig.add_axes([0.61, 0.10, 0.36, 0.225])
    ap.set(xlim=(-2 * H, 3 * H), ylim=(-1.25, 1.25), yticks=[-1, 0, 1], xticks=[-2 * H, -H, 0, H, 2 * H, 3 * H])
    ap.set_xticklabels(["$-2h$", "$-h$", "wall", "$h$", "$2h$", "$3h$"])
    ap.set_title(r"Tangential velocity $v_t$", loc="left", fontsize=11.5)
    ap.set_xlabel("distance from the wall", labelpad=1)
    ap.axvspan(-2 * H, 0, color=WALLBG, lw=0, zorder=0)
    ap.axvline(0, color=INK, lw=2)
    ap.axhline(0, color=MUTED, lw=0.8)
    if vf > 0:
        ap.scatter(Y[on], U[on], s=20, c=FLUID, ec=FLUID_D, lw=0.7, alpha=vf, zorder=3)
    if vg > 0:
        g = gh[on[gh]]
        ap.scatter(-Y[g], U[g] * st, s=20, c=GHOST, ec=GHOST_D, lw=0.9, alpha=vg, zorder=3)
        ap.plot(yp, P_f + st * P_g, color=INK, lw=2.2, alpha=vg, zorder=4)
        if stick in (0, 1):
            msg = r"slip: $\partial v_t/\partial n=0$ at the wall" if stick == 0 else r"stick: $v_t=0$ at the wall"
            fig.text(0.97, 0.3405, msg, ha="right", fontsize=11.5, color=GHOST_D, alpha=vg)
        ap.text(3 * H, -0.42, "SPH interpolation", ha="right", fontsize=10.5, alpha=vg)
        ap.plot([1.0 * H, 1.25 * H], [-0.33] * 2, color=INK, lw=2.2, alpha=vg)


if __name__ == "__main__":
    s0, s1 = P_f[0] + P_g[0], P_f[0] - P_g[0]
    print(
        f"kernel sum {S_fluid:.3f} -> {S_fluid + S_ghost:.3f}; "
        f"v_t at wall: slip {s0:.3f}, stick {s1:.1e}; {TOTAL:.1f} s"
    )
    if "--preview" in sys.argv:
        for n, t in enumerate([T[2] + 0.8, T[3] + 0.7, T[4] + 0.8, T[5] + 3, T[6] + 0.75, T[6] + 3]):
            draw(t)
            fig.savefig(f"preview{n}.png", dpi=DPI)
        sys.exit()
    save_video(fig, draw, TOTAL, FPS, NAME)
    for tag, t in (("slip", T[5] + 3), ("stick", T[6] + 3)):
        draw(t)
        save_still(fig, f"{NAME}_{tag}")
