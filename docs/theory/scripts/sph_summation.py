"""Animate the SPH summation  <f>_i = sum_j (m_j/rho_j) f_j W(r_ij, h)  in 2D.

For docs/theory/sph.rst.

Usage:  python3 docs/theory/scripts/sph_summation.py
            -> _static/sph_summation.mp4 (needs ffmpeg), figures/sph_summation.svg and .pdf
        python3 docs/theory/scripts/sph_summation.py --preview
            -> a few still frames in the current directory
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

from common import STYLE, save_still, save_video

# ---------------------------------------------------------------- parameters
NAME = "sph_summation"
DX, H = 0.1, 0.13  # Particle spacing, smoothing length
KAPPA = 2.0  # support radius = KAPPA * h
JITTER, SEED = 0.22, 4  # disorder (fraction of DX), random seed
FPS, DPI = 20, 100
T_CLOUD, T_GROW, T_NEIGH, T_TERM, T_HOLD, T_FADE = 1.2, 1.4, 1.4, 0.5, 3.2, 0.6


def kernel(r, h):
    """Wendland C2 in 2D, support 2h. Swap in your own kernel here."""
    q = np.asarray(r) / h
    return 7 / (4 * np.pi * h**2) * np.clip(1 - q / 2, 0, None) ** 4 * (1 + 2 * q)


def field(x, y):
    return 1.0 + 0.6 * x + 0.4 * np.sin(4 * y + 0.5)


# ----------------------------------------------------------------------- SPH
rng = np.random.default_rng(SEED)
g = np.arange(-10, 11) * DX
X, Y = (a.ravel() for a in np.meshgrid(g, g))
ic = X.size // 2  # Particle i, at the origin
dxy = rng.uniform(-JITTER, JITTER, (2, X.size)) * DX
dxy[:, ic] = 0
X, Y = X + dxy[0], Y + dxy[1]
m = DX**2  # rho_0 = 1
rho = (m * kernel(np.hypot(X[:, None] - X, Y[:, None] - Y), H)).sum(1)
f, r = field(X, Y), np.hypot(X, Y)
order = np.argsort(r)
order = order[r[order] < KAPPA * H]  # neighbours, nearest first
W = kernel(r, H)
term = (m / rho) * f * W
partial = np.concatenate([[0], np.cumsum(term[order])])
exact, N = float(field(0.0, 0.0)), len(order)

# -------------------------------------------------------------------- figure
INK, MUTED, GREY = "#1f2933", "#66717d", "#c3cad1"
BLUE, ORANGE = "#2b6cb0", "#c2410c"
blues = LinearSegmentedColormap.from_list("b", ["#ffffff", "#a9cbea"])
oranges = LinearSegmentedColormap.from_list("o", ["#fde3cf", "#f08a3c", "#a33207"])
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
L = 0.4
G = np.linspace(-L, L, 300)
GX, GY = np.meshgrid(G, G)
GW = kernel(np.hypot(GX, GY), H)
ease = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(t, 0, 1))

T1, T2 = T_CLOUD, T_CLOUD + T_GROW
T3 = T2 + T_NEIGH
T4 = T3 + N * T_TERM
T5 = T4 + T_HOLD
TOTAL = T5 + T_FADE


def draw(t):
    fig.clear()
    out = 1 - ease((t - T5) / T_FADE)  # fades back to the first frame
    grow = ease((t - T1) / T_GROW)
    neigh = ease((t - T2) / 0.6) * out
    s = np.clip((t - T3) / T_TERM, 0, N)  # terms processed so far
    k = min(int(s), N - 1)  # current term
    active = T3 <= t < T4
    frac = ease((s - k) / 0.6)
    done = k + 1 if s >= N else k

    # equation and step caption
    fig.text(
        0.03,
        0.915,
        r"$\langle f\rangle_i\;=\;\sum_{j}\;\frac{m_j}{\rho_j}"
        r"\;f_j\;W(r_{ij},h)$",
        fontsize=21,
        va="center",
    )
    if t < T1:
        cap = r"A cloud of Particles; we evaluate the field at Particle $i$"
    elif t < T2:
        cap = r"The kernel $W$ has compact support: a disc of radius $2h$"
    elif t < T3:
        cap = rf"Only the {N} Particles $j$ inside the support contribute ($j=i$ included)"
    elif t < T4:
        cap = r"Add the contributions one by one, nearest first"
    else:
        cap = r"The sum over all neighbours approximates $f(\mathbf{x}_i)$"
    fig.text(0.97, 0.915, cap, fontsize=11.5, ha="right", va="center", color=MUTED, alpha=out)

    # --- particles
    ax = fig.add_axes([0.03, 0.04, 0.48, 0.80])
    ax.set(xlim=(-L, L), ylim=(-L, L), aspect="equal", xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(False)
    R = KAPPA * H * grow
    if grow > 0:
        disc = Circle((0, 0), R, fc="none", ec=BLUE, lw=1.8, alpha=out, zorder=2)
        ax.add_patch(disc)
        im = ax.contourf(GX, GY, GW, levels=np.linspace(1e-9, GW.max(), 13), cmap=blues, alpha=out, zorder=1)
        im.set_clip_path(disc)
    inside = np.zeros(X.size, bool)
    inside[order] = True
    vis = (abs(X) < L - 0.015) & (abs(Y) < L - 0.015)
    far = vis & ~inside
    ax.scatter(X[far], Y[far], s=95, c=GREY, alpha=1 - 0.45 * neigh, lw=0, zorder=3)
    base = np.array(matplotlib.colors.to_rgb(GREY))
    for n, j in enumerate(order):
        fc, ec, size = base, base, 95.0 if n else 330.0
        if neigh > 0:
            fc = base + (1 - base) * neigh
            ec = base + (np.array(matplotlib.colors.to_rgb(ORANGE)) - base) * neigh
        lit = 1.0 if n < done else (frac if n == k and active else 0.0)
        if lit:
            c = np.array(oranges(term[j] / term.max())[:3])
            fc = fc + (c * out + base * (1 - out) - fc) * lit
        if active and n == k and n:
            size = 95 + 130 * np.sin(np.pi * np.clip(s - k, 0, 1))
        ax.scatter(X[j], Y[j], s=size, color=[fc], edgecolors=[ec], lw=1.4, zorder=5)
    if active and k > 0:
        j = order[k]
        ax.plot([0, X[j]], [0, Y[j]], color=INK, lw=1.6, zorder=4)
        u = np.array([X[j], Y[j]]) / r[j]
        ax.annotate(
            r"$j$",
            (X[j], Y[j]),
            xytext=tuple(u * 17),
            fontsize=17,
            textcoords="offset points",
            ha="center",
            va="center",
            zorder=8,
            bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="none", alpha=0.85),
        )
    ax.scatter(0, 0, s=330, fc="none", ec=INK, lw=2, zorder=6)
    ax.text(
        0, 0, r"$i$", fontsize=17, ha="center", va="center", zorder=8, color="white" if s > 0.3 and out > 0.5 else INK
    )
    if grow > 0.95:
        a = np.deg2rad(-90)
        ax.annotate(
            "support radius $2h$",
            (0, -R),
            xytext=(0, -13),
            color=BLUE,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=12,
            alpha=out,
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85 * out),
        )

    # --- kernel profile
    ak = fig.add_axes([0.61, 0.565, 0.36, 0.245])
    q = np.linspace(0, 2.3, 200)
    Wm = float(kernel(0, H))
    ak.set(xlim=(0, 2.3), ylim=(0, 1.12), yticks=[0, 0.5, 1], xticks=[0, 1, 2])
    ak.set_xticklabels(["0", "$h$", "$2h$"])
    ak.set_title(r"Kernel weight $W(r_{ij},h)\,/\,W(0,h)$", loc="left", fontsize=11.5)
    ak.set_xlabel(r"distance $r_{ij}$", labelpad=1)
    if grow > 0:
        qq = q[q <= 2.3 * grow]
        ak.fill_between(qq, kernel(qq * H, H) / Wm, color="#a9cbea", alpha=0.45 * out, lw=0)
        ak.plot(qq, kernel(qq * H, H) / Wm, color=BLUE, lw=2, alpha=out)
    nd = order[:done]
    ak.scatter(
        r[nd] / H,
        W[nd] / Wm,
        s=26,
        c=term[nd],
        cmap=oranges,
        vmin=0,
        vmax=term.max(),
        zorder=4,
        alpha=out,
        clip_on=False,
    )
    if active:
        j = order[k]
        ak.plot([r[j] / H] * 2, [0, W[j] / Wm], color=INK, lw=1.4)
        ak.scatter(
            r[j] / H, W[j] / Wm, s=75, color=[oranges(term[j] / term.max())], ec=INK, lw=1.4, zorder=5, clip_on=False
        )

    # --- running sum
    ap = fig.add_axes([0.61, 0.10, 0.36, 0.27])
    ap.set(xlim=(0.3, N + 0.7), ylim=(0, 1.3 * exact))
    ap.set_xticks([1] + list(range(5, N + 1, 5)))
    ap.set_title("Running sum", loc="left", fontsize=11.5)
    ap.set_xlabel("neighbours added", labelpad=1)
    ap.axhline(exact, color=INK, lw=1.2, ls=(0, (5, 4)))
    ap.text(0.5, exact * 1.04, rf"exact $f(\mathbf{{x}}_i)$ = {exact:.3f}", fontsize=11, va="bottom")
    n = np.arange(done)
    cols = oranges(term[order[:done]] / term.max())
    ap.bar(n + 1, partial[:done], color="#e3e7eb", width=0.8, alpha=out)
    ap.bar(n + 1, term[order[:done]], bottom=partial[:done], color=cols, width=0.8, alpha=out)
    if active:
        j = order[k]
        ap.bar(k + 1, partial[k], color="#e3e7eb", width=0.8)
        ap.bar(k + 1, term[j] * frac, bottom=partial[k], width=0.8, color=[oranges(term[j] / term.max())])
        msg = (
            rf"$j={'i' if k == 0 else k + 1}$:   {m / rho[j]:.4f} $\times$ {f[j]:.2f} $\times$ "
            rf"{W[j]:.2f}  =  {term[j]:.4f}"
        )
        fig.text(0.97, 0.445, msg, fontsize=11.5, ha="right", color=ORANGE)
    elif t >= T4:
        err = abs(partial[-1] - exact) / exact * 100
        fig.text(
            0.97,
            0.445,
            rf"$\langle f\rangle_i$ = {partial[-1]:.3f}   (error {err:.1f}%)",
            fontsize=12.5,
            ha="right",
            color=ORANGE,
            alpha=out,
        )


if __name__ == "__main__":
    print(f"{N} neighbours, <f>_i={partial[-1]:.4f}, exact={exact:.4f}, {TOTAL:.1f} s")
    if "--preview" in sys.argv:
        for n, t in enumerate([0.5, T1 + 0.8, T2 + 1, T3 + 0.3, T3 + 7.3 * T_TERM, T4 + 1]):
            draw(t)
            fig.savefig(f"preview{n}.png", dpi=DPI)
        sys.exit()
    save_video(fig, draw, TOTAL, FPS, NAME)
    draw(T4 + 1)
    save_still(fig, NAME)
