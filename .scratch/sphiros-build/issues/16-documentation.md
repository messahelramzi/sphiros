# User and developer documentation (Sphinx + Doxygen)

Type: build
Status: open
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

- [ ] `cmake --build <build> --target docs` builds the HTML with no Sphinx or Doxygen warnings (warnings as errors), locally and in CI.
- [ ] The user guide lets a newcomer build SPHiros and run `examples/sod.yaml` to a ParaView picture, following only the docs.
- [ ] Every input key in the parser appears in the input reference, with its default; a test fails if one is missing.
- [ ] The validation chapter shows every gated case with its set-up, exact solution, figures and L1 tables. The figures are generated from a validation run by a script that is in the repository.
- [ ] The API reference covers the public headers of `src/`.

## Decisions to agree before starting

- Breathe alone, or Exhale for the generated API tree.
- The theme (Furo, the Read the Docs theme, or PyData), and whether the docs are versioned or published (GitHub Pages) or only built.
- Whether the validation figures are committed (small PNG or SVG files) or built in CI from a validation run, which costs about 10 minutes.
- The language and tone: the GLOSSARY.md vocabulary throughout.

## Out of scope

- Rewriting code comments beyond what the API reference needs.
- Tutorials for cases the code cannot yet run (JWL, Tait, Grüneisen; the 2D Fortran cases).
