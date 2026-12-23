# Input file schema

Type: grilling
Status: open
Blocked by: 09, 11, 12

## Question

What is the full shape of a SPHiros input file, `sod.yaml` style? *From input to types* (ADR 0004) has already settled the named entries `eos:`, `material_models:` and `parts:`, strict parsing, and name references. This ticket decides the remaining sections:
- **Solver**: the formulation, density scheme and dissipation parameters.
- **Kernel and smoothing length**: the kernel choice and the h policy, as *Kernel and smoothing-length interface* decides them.
- **Time integration**: the integrator, fixed `dt` or `cfl`, and the end time or step count.
- **Initial Particles**: their source, which today is `mesh: "sphere"`. Is it a mesh file via meshio, a generator, or Particle files? And how are Particles assigned to Parts?
- **Boundaries**: mirror planes.
- **Output**: what to write and when, as *Output and restart through PDI* decides it.
- **Dimension**: a mandatory `dimension: 1|2|3` key, checked against the initial Particles (ADR 0005). Decide only its placement and spelling.
- **Units**: whether the file declares a unit system.
