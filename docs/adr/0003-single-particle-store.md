# One global struct-of-arrays Particle store, with ghosts appended and Parts as a tag

Status: accepted

All Particles of every Part live in one store, `Particles`. It is a fixed struct with one named Kokkos View per field, in struct-of-arrays layout. Vector and tensor fields are rank-2 `View<Real*[D]>` with the default layout of their memory space. Every View is in device memory only.

- **Parts as a tag.** Each Particle carries a `part_id`. Its EOS is found through a captured Part → EOS-id table (ADR 0002). There is no per-Part storage.
- **Ghosts appended.** Ghost Particles sit after the Owned Particles in the same Views: `[0, n_owned)` then `[n_owned, n_owned + n_ghost)`. The BVH is built over one contiguous range, and pair passes loop over the owned range only (ADR 0001).
- **Capacity.** Views have a capacity larger than their size. `Particles` alone grows them, all fields together, at the start of a ghost refresh or at a step boundary.
- **Identity.** An `int64` global id is each Particle's identity, so Particles may be reordered or migrated at any step boundary.
- **Field descriptors.** A host-side list of field descriptors (name, View, field class, halo point, output flag) drives halo exchange, output and restart.
- **Leapfrog half-step values.** These survive across steps, so they are registered in `Particles` as integrator-owned evolved state. They are not kept privately by the integrator.

## Considered options

- **Per-Part storage.** Rejected:
  - pairs that span two Parts (the Sod contact) would need cross-container indexing;
  - the BVH would have to merge several sets;
  - ADR 0002 already makes grouping by Part unnecessary.
- **Always allocate solid fields** (as the reference Fortran code's six-component stress and strain arrays do). Rejected, because pure-fluid runs would pay for them.
- **Solid fields only for solid Particles, with a compact index map.** Rejected for now. The index map would have to be rebuilt on every reorder and migration. It stays open as a later memory optimisation.
- **A separate ghost container.** Rejected, because every pair pass would have to index into two sets.
- **Separate x, y, z Views, or AoS structs.** Rejected. A rank-2 View is read by ArborX with no adapter, and Kokkos picks the layout per backend.

## Consequences

- **Mixed fluid–solid runs** (amended by *Material-model interface for solids*). Optional fields come in two groups, each allocated for *every* Particle when needed:
  - the **gradient group** (∇v, σ_dev), when any Part's material model is not Inviscid;
  - the **evolved-stress group** (s, ds/dt, history as `View<Real**>(n, n_hist_max)`), when any model has `has_evolved_stress`.

  A pure-Euler run allocates neither.
- **No index lasts across a step.** Anything that refers to a Particle across steps (output, restart, diagnostics) must use the global id.
- **Layout on output.** On CUDA the rank-2 Views are LayoutLeft, so output must deal with it. That is decided in *Output and restart through PDI*.
- **Precision.** It is a single build-time alias, `using Real = double;`, not a template parameter.
- **Rate fields persist across steps** (amended by *Rate-evaluation interface*). Liu's leapfrog predictor uses the previous step's rates, so dv/dt, dρ/dt and du/dt are owned-only fields that survive a step boundary, are permuted when Particles are reordered, and are written to checkpoints together with the half-step values and dt_{n−1}.
