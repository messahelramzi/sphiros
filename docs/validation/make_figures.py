#!/usr/bin/env python3
"""Profile figures of the validation chapter, against the exact solutions.

Usage (from the repository root, with a Python that has numpy, h5py and matplotlib):

    SPHIROS_EXE=<build>/src/sphiros python3 docs/validation/make_figures.py <work directory> [<figure>...]

<work directory> holds the validation runs: pass the ones ctest uses (<build>/tests/validation, which
has runs_1d/ and runs_2d/) to reuse them. A rung is rerun only if its input or the binary changed
(tests/validation/harness.py), so a fresh directory runs everything: about ten minutes on 16 threads.

Writes docs/validation/figures/<name>.svg and .pdf (HTML and LaTeX); they are committed, as the docs
build does not run the solver. Every run starts with the initial density smoothing, as the gates' do
(tests/validation/cases_1d.py, cases_2d.py). The kernel figure (kernels_sod) draws every kernel at
the finest rung of cases_kernels.py, from runs_kernels/. The 1D ladders and planar Sod are drawn with each
discretisation: <name> for number_density, <name>_mass and <name>_volume. Rerun after a change of numerics, with the baselines. Name figures
(e.g. 04_explosive_air_profiles) to write only those.
Vector output only: matplotlib 3.11's Agg rasteriser fails with the Spack FreeType 2.14.2.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "validation"))
import cases_1d  # noqa: E402
import cases_2d  # noqa: E402
import cases_kernels  # noqa: E402
import harness  # noqa: E402

FIGURES = Path(__file__).resolve().parent / "figures"
DISCRETISATIONS = ("number_density", "mass", "volume")
LABELS = {
    "rho": r"density $\rho$",
    "v": r"velocity $v$",
    "p": r"pressure $p$",
    "eint": r"internal energy $e_\mathrm{int}$",
}
EXACT = dict(color="black", lw=1.0, label="exact", zorder=3)
# One colour per rung, coarse (light) to fine (dark): every rung of the ladder is drawn.
RUNG_COLOURS = ("#9ecae1", "#4292c6", "#d6604d", "#67001f")
FINE = dict(color=RUNG_COLOURS[-1], lw=0.9)


def rung_styles(n):
    return [dict(color=c, lw=0.8) for c in RUNG_COLOURS[len(RUNG_COLOURS) - n :]]


plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "svg.hashsalt": "sphiros"})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.svg", metadata={"Date": None})
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote", name)


def four_panels():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8))
    return fig, dict(zip(harness.FIELDS, axes.flat))


def options(discretisation):
    """The run options of a discretisation, as the gates pass them (number_density is the default), so
    the figures reuse the gates' runs."""
    return {} if discretisation == "number_density" else {"discretisation": discretisation}


def suffix(discretisation):
    """The figure name's suffix and the title's note: number_density keeps the bare name."""
    return ("", "") if discretisation == "number_density" else (f"_{discretisation}", f", {discretisation} scheme")


def profiles_1d(case, rungs, work, name, discretisation="number_density"):
    """ρ, v, p, eint against x at the given refinements, with the exact solution: over the case's window
    where it has one (the gates measure there alone), else over its domain."""
    fig, ax = four_panels()
    lo, hi = case.window or case.domain
    x = np.linspace(lo, hi, 4001)
    for r, style in zip(rungs, rung_styles(len(rungs))):
        s = harness.run(case, r, work, **options(discretisation))
        inside = (s["x"] >= lo) & (s["x"] <= hi)
        s = {k: (v[inside] if k in ("x", *harness.FIELDS) else v) for k, v in s.items()}
        o = np.argsort(s["x"])
        for f in harness.FIELDS:
            ax[f].plot(s["x"][o], s[f][o], **style, label=f"SPHIROS, N = {case.particles(r)}")
    exact = dict(zip(harness.FIELDS, case.exact(s["time"], x)))
    for f in harness.FIELDS:
        ax[f].plot(x, exact[f], **EXACT)
        ax[f].set_title(LABELS[f])
        ax[f].set_xlabel("x")
        ax[f].grid(lw=0.3, alpha=0.5)
    ax["rho"].legend(frameon=False)
    fig.suptitle(f"{case.name} at t = {s['time']:.4g}{suffix(discretisation)[1]}", fontsize=9)
    save(fig, name + suffix(discretisation)[0])


def planar_sod(work, discretisation="number_density"):
    case = cases_2d.CASES["sod_2d"]
    fig, ax = four_panels()
    for n, style in zip(case.ladder, rung_styles(len(case.ladder))):
        s = harness.run(case, n, work, **options(discretisation))
        ours, y = case.numerical(s), s["points"][:, 1]
        row = np.abs(y - y[np.argmin(np.abs(y - case.height / 2))]) < 0.25 / n  # the row nearest mid-strip
        o = np.argsort(s["points"][row, 0])
        for f in harness.FIELDS:
            ax[f].plot(s["points"][row, 0][o], ours[f][row][o], **style, label=f"SPHIROS, n = {n}")
    x = np.linspace(0, 1, 4001)
    exact = case.exact({"time": s["time"], "points": np.column_stack([x, np.zeros_like(x)])})
    for f in harness.FIELDS:
        ax[f].plot(x, exact[f], **EXACT)
        ax[f].set_title(LABELS[f] + (r" ($v_x$)" if f == "v" else ""))
        ax[f].set_xlabel("x")
        ax[f].grid(lw=0.3, alpha=0.5)
    ax["rho"].legend(frameon=False)
    fig.suptitle(
        f"planar Sod in 2D at t = {s['time']:.3g}{suffix(discretisation)[1]}, the row of Particles at mid-strip",
        fontsize=9,
    )
    save(fig, "sod_2d_profiles" + suffix(discretisation)[0])


def sedov(work):
    case = cases_2d.CASES["sedov_2d"]
    fig, ax = four_panels()
    for n, style in zip(case.ladder, rung_styles(len(case.ladder))):
        s = harness.run(case, n, work)
        ours = case.numerical(s)
        r = np.hypot(s["points"][:, 0], s["points"][:, 1])
        edges = np.linspace(0, 0.8, min(161, 2 * n))  # bins no finer than the rung's spacing
        centre = 0.5 * (edges[1:] + edges[:-1])
        which = np.digitize(r, edges) - 1
        for f in harness.FIELDS:
            stats = np.array(
                [
                    np.percentile(ours[f][which == k], (5, 50, 95)) if np.any(which == k) else (np.nan,) * 3
                    for k in range(len(centre))
                ]
            )
            if n == case.ladder[-1]:
                ax[f].fill_between(
                    centre,
                    stats[:, 0],
                    stats[:, 2],
                    color=style["color"],
                    alpha=0.25,
                    lw=0,
                    label=f"SPHIROS, 5–95 %, n = {n}",
                )
            ax[f].plot(centre, stats[:, 1], **style, label=f"SPHIROS, median, n = {n}")
    n = case.ladder[-1]
    rr = np.linspace(1e-3, 0.8, 2000)
    exact = case.exact({"time": s["time"], "points": np.column_stack([rr, np.zeros_like(rr)])})
    for f in harness.FIELDS:
        ax[f].plot(rr, exact[f], **EXACT)
        ax[f].set_title(LABELS[f] + (" (radial)" if f == "v" else ""))
        ax[f].set_xlabel("r")
        ax[f].grid(lw=0.3, alpha=0.5)
    ax["eint"].set_yscale("log")
    ax["eint"].set_ylim(1e-5, 1e3)  # the exact eint diverges at r = 0
    ax["rho"].legend(frameon=False)
    fig.suptitle(f"Sedov–Taylor in 2D at t = {s['time']:.3g}: the Particles binned in r", fontsize=9)
    save(fig, "sedov_2d_profiles")

    # The density field: mass per cell of a 100 × 100 grid over the quarter.
    bins = 100
    mass, _, _ = np.histogram2d(
        s["points"][:, 0], s["points"][:, 1], bins=bins, range=((0, 1), (0, 1)), weights=s["mass"]
    )
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    image = ax.imshow(
        mass.T * bins * bins, origin="lower", extent=(0, 1, 0, 1), cmap="viridis", interpolation="nearest"
    )
    phi = np.linspace(0, np.pi / 2, 200)
    rs = case.solution.shock_radius(s["time"])
    ax.plot(rs * np.cos(phi), rs * np.sin(phi), color="white", lw=0.8, ls="--", label="exact shock")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(frameon=False, labelcolor="white", loc="upper right")
    fig.colorbar(image, ax=ax, label=r"$\rho$ (mass per cell / cell area)")
    ax.set_title(f"Sedov–Taylor, n = {n}, t = {s['time']:.3g}")
    save(fig, "sedov_2d_density")


def kernel_style(kernel, i):
    """The Gaussian dark and dashed (the reference, the other suites' kernel), the others one colour each."""
    if kernel == "gaussian":
        return dict(color="0.2", lw=0.9, ls="--")
    return dict(color=plt.get_cmap("tab10")(i), lw=0.8)


# The kernel figure's panels: (field, x window) on Sod's contact (x ≈ 0.69) and shock (x ≈ 0.85), where
# the kernels differ; at full scale they overlap.
KERNEL_ZOOMS = (
    ("rho", (0.64, 0.74), "contact"),
    ("rho", (0.83, 0.88), "shock"),
    ("eint", (0.64, 0.74), "contact"),
    ("p", (0.64, 0.74), "contact"),
)


def kernels_figure(base, work, profile, xlabel, title, name):
    """Every kernel at the finest rung against the exact solution, in the windows of KERNEL_ZOOMS.
    profile(case, state) gives the sorted abscissa and {field: values}, then the exact solution's."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8))
    for i, kernel in enumerate(cases_kernels.KERNELS):
        case = cases_kernels.CASES[(base, kernel)]
        x, ours, xe, exact = profile(case, harness.run(case, case.ladder[-1], work))
        for ax, (f, (lo, hi), _) in zip(axes.flat, KERNEL_ZOOMS):
            inside = (x >= lo) & (x <= hi)
            ax.plot(
                x[inside],
                ours[f][inside],
                **kernel_style(kernel, i),
                label=f"{kernel}, η = {cases_kernels.ETA[kernel]:g}",
            )
    for ax, (f, (lo, hi), where) in zip(axes.flat, KERNEL_ZOOMS):
        inside = (xe >= lo) & (xe <= hi)
        ax.plot(xe[inside], exact[f][inside], **EXACT)
        ax.set_title(f"{LABELS[f]}, at the {where}")
        ax.set_xlabel(xlabel)
        ax.grid(lw=0.3, alpha=0.5)
    axes[0, 0].legend(frameon=False, fontsize=6)
    fig.suptitle(title, fontsize=9)
    save(fig, name)


def sod_profile(case, state):
    lo, hi = case.window or case.domain
    o = np.argsort(state["x"])
    xe = np.linspace(lo, hi, 4001)
    return (
        state["x"][o],
        {f: state[f][o] for f in harness.FIELDS},
        xe,
        dict(zip(harness.FIELDS, case.exact(state["time"], xe))),
    )


def main(work, only=()):
    work = Path(work).resolve()
    runs_1d, runs_2d = work / "runs_1d", work / "runs_2d"
    figures = {"sod_profiles": lambda: profiles_1d(cases_1d.CASES["sod"], (1,), runs_1d, "sod_profiles")}
    # Every ladder with each discretisation the gates run (Sedov: one mass, number_density only).
    for d in DISCRETISATIONS:
        tail = suffix(d)[0]
        for name in (
            "01_air_air",
            "02_water_water",
            "03_water_air",
            "04_explosive_air",
            "05_explosive_water_tait",
            "06_explosive_water_gruneisen",
            "07_water_cavitation",
        ):
            figures[f"{name}_profiles{tail}"] = lambda n=name, d=d: profiles_1d(
                cases_1d.CASES[n], cases_1d.CASES[n].ladder, runs_1d, f"{n}_profiles", d
            )
        figures[f"sod_ladder_profiles{tail}"] = lambda d=d: profiles_1d(
            cases_1d.CASES["sod"], cases_1d.CASES["sod"].ladder, runs_1d, "sod_ladder_profiles", d
        )
        figures[f"sod_2d_profiles{tail}"] = lambda d=d: planar_sod(runs_2d, d)
    figures["sedov_2d"] = lambda: sedov(runs_2d)
    runs_kernels = work / "runs_kernels"
    sod = cases_kernels.BASES["sod"][0]
    figures["kernels_sod"] = lambda: kernels_figure(
        "sod",
        runs_kernels,
        sod_profile,
        "x",
        f"Sod in 1D with each kernel, N = {sod.particles(sod.ladder[-1])}, t = {sod.end_time:g}",
        "kernels_sod",
    )
    for name, make in figures.items():
        if not only or name in only:
            make()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
