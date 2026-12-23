# Input file schema

Type: grilling
Status: open
Blocked by: 09, 11, 12

## Question

What is the full shape of a SPHiros input file, `sod.yaml` style? *From input to types* (ADR 0004) has already settled the named entries `eos:`, `material_models:` and `parts:`, strict parsing, and name references. This ticket decides the remaining sections:
- **Solver**: the formulation, the momentum discretisation (`pa_sph` 1, 2 or 4) and the Price/Zisis dissipation coefficients, which default to the Fortran values (ADR 0006).
- **Kernel and smoothing length**: the kernel (`gaussian` | `cubic_spline`), η (default 1.2), the discretisation (`mass` | `volume` | `number_density`), and the `initial_density: {method, shepard, tolerance, max_iterations}` block. All are settled by *Kernel and smoothing-length interface*; decide only their placement.
- **Time integration**: the integrator, fixed `dt` or `cfl`, and the end time or step count.
- **Initial Particles**: their source, which today is `mesh: "sphere"`. Is it a mesh file via meshio, a generator, or Particle files? And how are Particles assigned to Parts?
- **Boundaries**: mirror planes.
- **Output**: VTKHDF output and HDF5 checkpoints are settled (ADR 0007). Decide the keys for which fields to write, the output and checkpoint frequency (by steps or by time), file-name prefixes, and how a restart is requested.
- **Dimension**: a mandatory `dimension: 1|2|3` key, checked against the initial Particles (ADR 0005). Decide only its placement and spelling.
- **Units**: whether the file declares a unit system.
