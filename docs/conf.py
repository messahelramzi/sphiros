"""Sphinx configuration of the SPHiros documentation (build ticket 16).

Built by the CMake target `doc` (docs/CMakeLists.txt), which runs Doxygen first and passes its XML
directory as SPHIROS_DOXYGEN_XML. By hand, from the repository root:

    doxygen <build>/docs/Doxyfile
    SPHIROS_DOXYGEN_XML=<build>/docs/doxygen/xml sphinx-build -W --keep-going -b html docs <build>/docs/html

Maths is rendered at build time by LaTeX (imgmath, SVG), so the pages need no network to display.
The validation tables and convergence plots are generated from the committed baselines when the
build starts (_ext/sphiros_validation.py).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "_ext"))

project = "SPHiros"
author = "The SPHiros developers"
copyright = "2026, The SPHiros developers"
version = release = os.environ.get("SPHIROS_VERSION", "0.1.0")

extensions = [
    "sphinx.ext.imgmath",
    "breathe",
    "myst_parser",
    "sphiros_validation",
    "sphiros_api",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
exclude_patterns = ["doxygen_mainpage.md", "_build", "html", "latex", "Doxyfile.in", "validation/_generated/*.rst"]
primary_domain = "cpp"
highlight_language = "none"

# -- Maths: LaTeX → SVG at build time ----------------------------------------------------------------
imgmath_image_format = "svg"
imgmath_use_preview = True
imgmath_font_size = 13
imgmath_latex_preamble = r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}"

# -- Markdown (ADRs, standards, glossary) --------------------------------------------------------------
myst_heading_anchors = 3
# The ADRs link to the design tickets in .scratch/, which are not part of the site.
suppress_warnings = ["myst.xref_missing"]

# -- API reference -----------------------------------------------------------------------------------------
breathe_projects = {"sphiros": os.environ.get("SPHIROS_DOXYGEN_XML", str(ROOT / "build" / "docs" / "doxygen" / "xml"))}
breathe_default_project = "sphiros"
breathe_default_members = ("members",)
breathe_show_include = True

# -- HTML --------------------------------------------------------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_title = "SPHiros documentation"
html_static_path = ["_static"]
html_css_files = ["sphiros.css"]
html_theme_options = {"navigation_depth": 3, "collapse_navigation": False}
html_show_sourcelink = False

# -- LaTeX / PDF -----------------------------------------------------------------------------------------
latex_engine = "xelatex"  # Unicode text (ρ, ∇, ≤); fonts: GNU FreeFont
# Plain booktabs tables: Sphinx's default `colorrows` style loops on \everycr ("TeX capacity
# exceeded") with the colortbl of TeX Live 2026.
latex_table_style = ["booktabs"]
latex_documents = [(root_doc, "sphiros.tex", "SPHiros documentation", author, "manual")]
latex_elements = {
    "papersize": "a4paper",
    "pointsize": "10pt",
    "preamble": r"\usepackage{amsmath}\usepackage{bm}",
}
