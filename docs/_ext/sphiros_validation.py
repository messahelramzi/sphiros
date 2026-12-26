"""Generates the validation chapter's tables and convergence plots (build ticket 16).

When the build starts, every case of tests/validation/cases_1d.py and cases_2d.py gets, from the
committed baselines (baseline_1d.json, baseline_2d.json, the values the CI regression gate holds):

  validation/_generated/table_<case>.rst   an L1 table per resolution with the fitted orders;
  validation/_generated/order_<case>.svg   L1 against resolution, log-log, with the fitted slopes,
                     and .pdf            as SVG for HTML and PDF for LaTeX (`.. image:: ….*` picks);
  validation/_generated/compare_<case>.rst the three discretisations side by side (build ticket 17):
                                           the finest rung's L1 and the fitted orders, for every case
                                           with "<case> mass" and "<case> volume" baselines.

Figures are vector: matplotlib 3.11's Agg rasteriser fails on every glyph with the Spack FreeType
2.14.2 ("raster overflow"), and vector output is sharper anyway.

So the chapter cannot drift from the gates. The profile figures need the run outputs instead: they are
made by docs/validation/make_figures.py and committed.
"""
import json
import sys
from pathlib import Path

from _write import write_if_changed

DOCS = Path(__file__).resolve().parents[1]
VALIDATION = DOCS.parent / "tests" / "validation"
OUT = DOCS / "validation" / "_generated"
FIELDS = ("rho", "v", "p", "u")
LABELS = {"rho": "ρ", "v": "v", "p": "p", "u": "u"}
TEX = {"rho": r"$\rho$", "v": r"$v$", "p": r"$p$", "u": r"$u$"}


def _order(ns, values):
    import numpy as np

    return float(-np.polyfit(np.log(ns), np.log(values), 1)[0])


def _table(title_column, rows):
    """A list-table: rows is [(rung label, particles or None, {field: L1})]."""
    has_particles = any(r[1] is not None for r in rows)
    header = [title_column] + (["Particles"] if has_particles else []) + [LABELS[f] for f in FIELDS]
    lines = [".. list-table::", "   :header-rows: 1", "   :class: sphiros-numbers", ""]
    lines.append("   * - " + "\n     - ".join(header))
    for label, particles, values in rows:
        cells = [str(label)] + ([str(particles) if particles is not None else ""] if has_particles else [])
        cells += [values[f] if isinstance(values[f], str) else f"{values[f]:.3e}" for f in FIELDS]
        lines.append("   * - " + "\n     - ".join(cells))
    return "\n".join(lines) + "\n"


def _plot(path, ns, results, xlabel, gated):
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=130)
    for field, marker in zip(FIELDS, "osD^"):
        values = [results[n][field] for n in ns]
        if not all(v > 0 and np.isfinite(v) for v in values):
            continue
        order = _order(ns, values)
        style = "-" if field in gated else ":"
        ax.loglog(ns, values, style, marker=marker, label=f"{TEX[field]}  (order {order:.2f})")
    ref = np.array(ns, dtype=float)
    first = min(results[ns[0]][f] for f in gated)
    ax.loglog(ref, 0.5 * first * (ref[0] / ref) ** 0.5, color="0.6", lw=0.8, ls="--", label="order 0.5")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("L1 error")
    ax.grid(True, which="both", lw=0.3, alpha=0.5)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for suffix in (".svg", ".pdf"):
        fig.savefig(path.with_suffix(suffix), metadata={"Date": None} if suffix == ".svg" else {"CreationDate": None})
    plt.close(fig)


def _case(name, stored, rung_column, xlabel, particles=None):
    """The table and plot of one case from its stored {resolution: {field: L1}}: one row per rung (with
    the Particle count when given), then the fitted orders."""
    results = {int(n): v for n, v in stored.items()}
    ns = sorted(results)
    rows = [(n, particles(n) if particles else None, results[n]) for n in ns]
    orders = {f: f"**{_order(ns, [results[n][f] for n in ns]):.2f}**" for f in FIELDS}
    rows.append(("order", None, orders))
    write_if_changed(OUT / f"table_{name}.rst", _table(rung_column, rows))
    _plot(OUT / f"order_{name}", ns, results, xlabel, ("rho", "p"))


DISCRETISATIONS = ("number_density", "mass", "volume")


def _compare(name, baseline, rung_column):
    """The discretisations of one case: per discretisation, the finest rung's L1 and the orders."""
    keys = [name if d == "number_density" else f"{name} {d}" for d in DISCRETISATIONS]
    if not all(k in baseline for k in keys):
        return
    lines = [".. list-table::", "   :header-rows: 1", "   :class: sphiros-numbers", ""]
    lines.append("   * - " + "\n     - ".join(["discretisation", ""] + [LABELS[f] for f in FIELDS]))
    for d, key in zip(DISCRETISATIONS, keys):
        results = {int(n): v for n, v in baseline[key].items()}
        ns = sorted(results)
        finest = results[ns[-1]]
        lines.append("   * - " + "\n     - ".join([f"``{d}``", f"L1, {rung_column} = {ns[-1]}"] +
                                                 [f"{finest[f]:.3e}" for f in FIELDS]))
        lines.append("   * - " + "\n     - ".join(["", "order"] +
                                                 [f"{_order(ns, [results[n][f] for n in ns]):.2f}" for f in FIELDS]))
    write_if_changed(OUT / f"compare_{name}.rst", "\n".join(lines) + "\n")


def generate(app=None):
    sys.path.insert(0, str(VALIDATION))
    import cases_1d
    import cases_2d

    OUT.mkdir(parents=True, exist_ok=True)
    baseline_1d = json.loads((VALIDATION / "baseline_1d.json").read_text())
    for name, case in cases_1d.CASES.items():
        _case(name, baseline_1d[name], "N", "Particles N")
        _compare(name, baseline_1d, "N")
    baseline_2d = json.loads((VALIDATION / "baseline_2d.json").read_text())
    for name, case in cases_2d.CASES.items():
        _case(name, baseline_2d[name], "n", "Particles per unit length n", particles=case.particles)
        _compare(name, baseline_2d, "n")


def setup(app):
    app.connect("builder-inited", generate)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
