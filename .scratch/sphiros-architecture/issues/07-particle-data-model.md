# Particle data model

Type: grilling
Status: resolved
Blocked by: 01, 06
Assignee: Ramzi MESSAHEL

## Question

How are Particle fields stored? Cover: SoA Kokkos Views vs. AoS vs. hybrid; one global particle set vs. per-Part storage (and how Part membership is recorded); how optional solid fields (stress tensor, plastic strain, history variables) are carried without burdening fluid runs; memory spaces and layouts.

Input from *CRTP dispatch granularity* (ADR 0002): the EOS stage dispatches per Particle by EOS id, so the data model does **not** need Particles grouped or sorted by Part. A per-Particle EOS id, or a Part id plus a Part → EOS map, must be readable on the device.

## Answer

Resolved by grilling on 2026-12-24. The ADR is `docs/adr/0003-single-particle-store.md`. The glossary gained **Owned Particle**.

- **Store.** One global store, `Particles`: a fixed struct with one named Kokkos View per field (struct-of-arrays).
  - Vector and tensor fields are rank-2 `View<Real*[D]>` with the memory space's default layout (LayoutLeft on GPU, LayoutRight on CPU).
  - All Views are in the default device memory space: no UVM, no `SharedSpace`, and no host mirrors in the core.
  - Kernels capture only the Views they need.
- **Part membership.** Each Particle has a `part_id`, and its EOS comes from a captured Part → EOS-id table. There is no per-Part storage and no grouping by Part.
- **Ghost Particles** are appended after the Owned Particles in the same Views: `[0, n_owned)`, then `[n_owned, n_owned + n_ghost)`.
- **Capacity.** Views have a capacity larger than their size. `Particles` alone grows every field together through `ensureCapacity(n)` with a growth factor (for example 1.25×), only at the start of a ghost refresh or at a step boundary, never inside a kernel.
- **Field classes.** Each field has one class:

  | class | fields | slots | carried in a halo? |
  |---|---|---|---|
  | constant | mass, `part_id`, global id | owned + ghost | yes |
  | evolved state | x, v, ρ, u (later s, εₚ, history), plus the leapfrog half-step values, registered by `Leapfrog` | owned + ghost | yes |
  | derived per step | h, p, c, Ω (later σ, ∇v) | owned + ghost | at the agreed halo points |
  | rates | dv/dt, dρ/dt, du/dt (later ds/dt) | owned only | no; they persist across steps for Liu's predictor and go into checkpoints (amended by *Rate-evaluation interface*) |
  | intra-step temporaries | whatever `Leapfrog` needs within one step | owned only | no; private to `Leapfrog` |

- **Field descriptors.** A host-side list (name, View, class, halo point, output flag) drives halo exchange, output and restart, so none of them hard-codes field names.
- **Solid field group.** s, εₚ, history, ∇v and σ are allocated for every Particle when any Part uses a solid material model, and not at all otherwise. History variables are `View<Real**>(n, n_hist_max)`, where n_hist_max is the largest count any material model in use declares.
- **Identity.** An `int64` global id per Particle. Particles may be reordered (for example sorted along a space-filling curve) or migrated at any step boundary, and no array index survives a step. How often to sort is performance tuning, which is out of scope.
- **Precision.** A project-wide `using Real = double;`, switchable at build time. It is not a template parameter.

The Fortran comparison point is `sph_lml.f90:60-75`: one flat set of arrays sized `mem*nsph` for real and mirror Particles, and `sig` and `eps` always allocated.
