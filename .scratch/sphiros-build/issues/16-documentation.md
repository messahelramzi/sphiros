# User and developer documentation (Sphinx + Doxygen)

Type: build
Status: done (2026-12-26)
Blocked by: 14, 15

## Goal

Professional HTML documentation for users and developers, built from the repository. It explains what SPHiros solves, how to run it, how it is built inside, and how it is validated, with the test cases explained and their results shown.

Spec: [spec.md](../../sphiros-architecture/spec.md) (all sections are source material), ADRs in `docs/adr/`, `docs/standards/device-code.md`, `GLOSSARY.md`.

## Scope

- **Toolchain:**
  - Sphinx, with Doxygen XML brought in through Breathe (or Exhale) for the C++ API, and MathJax for the equations.
  - A CMake target, `docs`, and a CI job that builds the docs with warnings as errors.
  - Sources under `docs/`, beside the existing `adr/` and `standards/`.
  - None of the tools is installed locally (`sphinx`, `breathe` and `doxygen` are all missing), so installing them needs the user's approval, through Spack or pip.
- **User guide:**
  - Installing and building: dependencies, the Spack environment, CMake presets, OpenMP and CUDA backends.
  - Running a simulation: the command line, MPI.
  - The input file reference, every section and key with its default and checks, generated from or checked against the parser so it cannot drift.
  - Units, Parts and EOS choices.
  - Mirror planes.
  - Output and ParaView: VTKHDF, the `.series` file, the ParaView version that reads it.
  - Checkpoints, `--restart` and the `dt_min` stop.
  - Worked examples from `examples/`.
- **Theory manual:**
  - The SPH formulation from spec §4–§7: kernels, smoothing length, continuity, momentum and energy with grad-h terms.
  - The Price/Zisis dissipation, the radial and `fortran` viscosity forms with their conservation argument, and the leapfrog with the CFL bound.
  - The EOSs.
  - The departures from the Fortran code, and why.
- **Validation chapter, with the test cases explained and their results:**
  - Each case (Fortran 1D 01–03, `sod.yaml`, planar Sod 2D, Sedov 2D) gets:
    - its physics and set-up;
    - its exact solution (the Riemann solver, the Sedov ODEs);
    - the ladder;
    - the L1 norm and the gates.
  - Results as tables and figures: profiles against the exact solution at each rung, and L1 against N with the fitted order. They are produced by a script from the validation runs (`ctest -L validation` work directories), not pasted by hand.
  - The findings: `conductivity_across_parts: false` for multi-Part runs, case 01's CFL limit at fixed dt, and ticket 14's viscosity and `alpha_rho` decisions.
- **Developer guide:**
  - The architecture: the store, two-pass pipeline, tag dispatch and the (Part, cell) sort, ghosts and the MPI halo, the observer chain.
  - The ADRs, rendered.
  - The device-code standard (G-02, DEV-*), the glossary.
  - How to add an EOS, a kernel, a material model or an output field.
  - The test suite: layout, labels, mutation checking, the CUDA check build.
  - The contribution workflow.
- **API reference:**
  - Doxygen of the public headers under `src/`, with the existing `///` comments.
  - Documentation gaps found on the way are listed, not all filled in this ticket.

## Acceptance criteria

- [x] `cmake --build <build> --target docs` builds the HTML with no Sphinx or Doxygen warnings (warnings as errors), locally and in CI.
- [x] The user guide lets a newcomer build SPHiros and run `examples/sod.yaml` to a ParaView picture, following only the docs.
- [x] Every input key in the parser appears in the input reference, with its default; a test fails if one is missing.
- [x] The validation chapter shows every gated case with its set-up, exact solution, figures and L1 tables. The figures are generated from a validation run by a script that is in the repository.
- [x] The API reference covers the public headers of `src/`.

## Decisions to agree before starting

- Breathe alone, or Exhale for the generated API tree.
- The theme (Furo, the Read the Docs theme, or PyData), and whether the docs are versioned or published (GitHub Pages) or only built.
- Whether the validation figures are committed (small PNG or SVG files) or built in CI from a validation run, which costs about 10 minutes.
- The language and tone: the GLOSSARY.md vocabulary throughout.

## Out of scope

- Rewriting code comments beyond what the API reference needs.
- Tutorials for cases the code cannot yet run (JWL, Tait, Grüneisen; the 2D Fortran cases).

## Decisions (user and implementation, 2026-12-25/26)

- **Tools** (user: "add breath, instaal also latex needed", "user-space install"): Sphinx 8.3 with the Read the Docs theme, Breathe 4.36 (no Exhale), MyST 5.1 for the Markdown pages, Doxygen 1.17 (XML only), matplotlib. Installed through Spack (`build-claude/docenv.sh`); LaTeX is a user-space TinyTeX (TeX Live 2026) in `~/apps/TinyTeX`.
- **Maths offline**: `sphinx.ext.imgmath` renders LaTeX to SVG at build time instead of MathJax, so the pages need no network.
- **Targets**: `doc` (the existing CI name; `docs` is an alias, the acceptance criterion's name) runs Doxygen then `sphinx-build -W --keep-going`, HTML in `<build>/docs/html`; `doc_pdf` builds the PDF manual with XeLaTeX (Unicode text) in `<build>/docs/latex/sphiros.pdf`. Serial Sphinx: `-j auto` with Breathe grew to 4 GB and lost a worker.
- **Input reference**: Sphinx `confval` entries, one per key path (`solver.dissipation.alpha_rho`, `parts[].eos`). `tests/docs/check_input_reference.py` (ctest `docs_input_reference`, standard-library Python) reads every `checkKeys` list of parse.cpp (placed by the parse function it sits in), `kSections` and the types' `params`, and fails on a missing or stale entry, an entry with neither `required` nor a default, a literal default that differs from the code (the struct member of that name or the type's `optional`), or an unmentioned type, kernel or output field.
- **Validation results**: the tables and convergence plots are generated at build time from the committed baselines (`docs/_ext/sphiros_validation.py`), so they are the values CI gates. The profile figures need the runs: `docs/validation/make_figures.py` draws every rung from the ctest run directories (`harness.run` reruns a rung only if its input or the binary changed) and they are committed as SVG (HTML) and PDF (LaTeX), about 1 MB in all. Vector only: matplotlib 3.11's Agg rasteriser fails on every glyph with the Spack FreeType 2.14.2.
- **API reference**: one page per module, generated from the Doxygen XML (`docs/_ext/sphiros_api.py`): each class, struct and concept, and each namespace-scope function, alias, enum and constant, under the file that declares it; `detail`, specialisations and nested types left out. `doxygenfile` could not be used: rendering namespaces per file declares `sphiros` many times. Undocumented members are not rendered: with them the build took 13 min and 4.3 GB against 36 s and 190 MB.
- **CI**: the Spack environment gains py-sphinx, py-sphinx-rtd-theme, py-breathe, py-myst-parser and py-matplotlib; LaTeX comes from apt (texlive-latex-extra, texlive-xetex, fonts-freefont-otf, dvisvgm, latexmk). The release job builds `doc` and `doc_pdf`; the deploy publishes `<build>/docs/html` and the PDF (no longer the source `docs/`).
- **Code touched for the docs**: `/// \cond` around the ArborX trait specialisations (Doxygen cannot place their scopes); `initialiseDensity`'s lambda default argument became `detail::singleRankMax` (Sphinx's C++ parser cannot read a lambda); `harness.py` imports pytest inside `check_baseline`, so the docs can import it.
- **GLOSSARY**: *Resolution ladder* and *Validation gate*.

## Done

- `docs/`: `conf.py`, `Doxyfile.in` (moved from the root), `CMakeLists.txt`, `index.rst`; `user/` (install, quick start with Sod, running, input reference, output and ParaView, checkpoint and restart, examples); `theory/` (equations, kernels, dissipation with the viscosity argument, time integration, parallelism, departures from the Fortran); `validation/` (gates and L1, the 1D and 2D cases with tables, convergence plots, profiles at every rung and findings, the exact solvers, reproducibility and restart; `make_figures.py`, `figures/`); `developer/` (architecture, extending, testing, writing documentation, the device-code standard, the ADRs, the glossary, contributing); `api/`.
- Verified: `doc` and `doc_pdf` build with no warning (Doxygen WARN_AS_ERROR, Sphinx -W), about 35 s, 97-page PDF; `docs_input_reference` red before the page, green after, and mutation-checked (a dropped, stale or new key, a new EOS parameter, an unplaced parse function, a dropped type name, five changed defaults, a dropped default); full suite passes (validation label run on its own: with `-j 8` the ladders oversubscribe the cores and time out).
- **Documentation gaps** (not filled, as the ticket allows): 38 of 128 public classes, functions, aliases and enums have no `///` comment, many having a file-top `//` comment Doxygen does not read: common `Real`, `TypeList`, `required`, `optional`, `planePair`; driver `CheckpointWriter`, `OutputWriter`, `CommandLine`; eos `IdealGas`, `EOSTypes`; ghosts `GhostRefresh`, `MPIHalo`; input `SimulationInput` and its parts (`SimulationInfo`, `PartInfo`, `SolverConfig`, `InitialDensity`, `InitialDensityMethod`, `MirrorPlane`, `OutputConfig`, `CheckpointConfig`, …); io `VTKHDFStaging`; kernels `Gaussian`, `CubicSpline`, `KernelTypes`; material_models `Inviscid`, `MaterialModelTypes`; neighbour_search `BVHSearch`, `BruteForceSearch`, `remoteKey`, `remoteRank`, `remoteIndex`; particles `FieldDescriptor`, `PointCloud`, `descriptor`; spatial_solvers `SpatialSolver`; time_integrators `Leapfrog`. Their members are mostly undocumented too, so the API pages show their declarations without member lists.
- **Follow-up (2026-12-26): gaps closed, Doxygen HTML added.** Every file has a `/// \file` block and every class, member (private ones included), function, alias and constant outside the `detail` namespaces has a comment; `docs/check_doc_coverage.py` fails `doc_doxygen` on any new gap. Doxygen also writes its complete HTML reference (internals, sources, Graphviz graphs, search), copied to `<site>/doxygen/` and reached from `developer/cpp_reference.rst`. The `detail` namespaces (213 device functors, captured Views and type-list helpers) remain without comments.
