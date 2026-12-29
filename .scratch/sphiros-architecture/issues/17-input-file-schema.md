# Input file schema

Type: grilling
Status: resolved
Blocked by: 09, 11, 12
Assignee: Ramzi MESSAHEL

## Question

What is the full shape of a SPHiros input file, `sod.yaml` style? *From input to types* (ADR 0004) has already settled the named entries `eos:`, `material_models:` and `parts:`, strict parsing, and name references. This ticket decides the remaining sections:
- **Solver**: the formulation, the momentum discretisation (`mass`, `volume` or `number_density`) and the Price/Zisis dissipation coefficients, which default to the reference Fortran code's values (ADR 0006).
- **Kernel and smoothing length**: the kernel (`gaussian` | `cubic_spline`), η (default 1.2), the discretisation (`mass` | `volume` | `number_density`), and the `initial_density: {method, shepard, tolerance, max_iterations}` block. All are settled by *Kernel and smoothing-length interface*; decide only their placement.
- **Time integration**: the integrator, fixed `dt` or `cfl`, and the end time or step count.
- **Initial Particles**: their source, which today is `mesh: "sphere"`. Is it a mesh file via meshio, a generator, or Particle files? And how are Particles assigned to Parts?
- **Boundaries**: mirror planes.
- **Output**: VTKHDF output and HDF5 checkpoints are settled (ADR 0007). Decide the keys for which fields to write, the output and checkpoint frequency (by steps or by time), file-name prefixes, and how a restart is requested.
- **Dimension**: a mandatory `dimension: 1|2|3` key, checked against the initial Particles (ADR 0005). Decide only its placement and spelling.
- **Units**: whether the file declares a unit system.

## Answer

Resolved by grilling on 2026-12-24. No ADR was written. `examples/sod.yaml` is rewritten to this schema during the build.

```yaml
simulation:       {name: sod, dimension: 1, units: "SI"}     # dimension required (ADR 0005); units is an optional free-text label
eos:              [ {name: gas, type: IdealGas, gamma: 1.4, pcutoff: 1.0e-6} ]      # ADR 0004
material_models:  [ {name: inviscid, type: Inviscid} ]
parts:            [ {name: left, eos: gas, material_model: inviscid},
                    {name: right, eos: gas, material_model: inviscid} ]
particles:
  lattice:                                    # and/or `file:`
    - {part: left,  box: [[0.0], [0.5]], spacing: 0.00125, state: {rho: 1.0,   p: 1.0, v: [0.0]}}
    - {part: right, box: [[0.5], [1.0]], spacing: 0.01,    state: {rho: 0.125, p: 0.1, v: [0.0]}}
  # file: {path: examples/sphere.pvtu, part_field: partId, part_map: {0: core}, mass: mass}
solver:
  formulation:     compressible
  discretisation:  number_density             # mass | volume | number_density
  kernel:          {type: gaussian, eta: 1.2} # gaussian | cubic_spline
  dissipation:     { ... }                    # Price/Zisis coefficients, reference defaults (ADR 0006)
  initial_density: {method: none}             # summation: {shepard: true, tolerance: 1.0e-10, max_iterations: 50}
time_integration: {scheme: leapfrog, cfl: 0.3, end_time: 0.2}   # exactly one of dt | cfl; optional max_steps
boundaries:
  mirror_planes:  [ {point: [0.0], normal: [-1.0], type: slip}, {point: [1.0], normal: [1.0], type: slip} ]
output:           {prefix: out/sod, every: {time: 0.01}, fields: [rho, p, u, v, h]}
checkpoint:       {prefix: chk/sod, every: {steps: 500}, keep: 2}
```

- **Sections.** `simulation`, `eos`, `material_models`, `parts`, `particles`, `solver`, `time_integration`, `boundaries`, `output`, `checkpoint`. Parsing is strict (ADR 0004).
- **Initial Particles.** Lattice generators per region (`{part, box, spacing, state}`, with mass = ρ × spacing^D), or a meshio-readable file (`path`, `part_field` + `part_map` from integers to Part names, an optional `mass` array), or both. A file is read on rank 0, then distributed by the one-time partition (ADR 0009).
- **Initial state.** `state: {rho, p | u, v}`, with exactly one of p or u. A given p becomes u through the EOS's `energyFromPressure`. For file input, point-data arrays named `rho`, `p`/`u` and `v` override the YAML values for individual Particles.
- **Time integration.** `{scheme: leapfrog, end_time, max_steps?}` plus exactly one of `dt` or `cfl`. In CFL mode, the first dt comes from the start-up rate evaluation.
- **Output.**
  - `output: {prefix, every: {steps: N} | {time: T}, fields}`. `fields` defaults to all evolved and derived fields; x, global id and `part_id` are always written.
  - `checkpoint: {prefix, every, keep}`.
  - **Restart is the CLI flag `--restart <file>`**, not a YAML key.
- **Boundaries.** `mirror_planes: [{point, normal, type: slip | stick}]`, with the type per plane (replacing the reference Fortran code's single global boundary type). Vectors are checked against `dimension`.
- **Units.** SPHiros is unit-agnostic: values are in any consistent system, and there is no conversion. The optional `simulation.units` label is copied into output metadata.

## Addendum (from *Interaction across Parts*)

`solver.dissipation` gains `conductivity_across_parts: true | false` (default `true`), which turns off the energy-conductivity term for pairs from different Parts.
