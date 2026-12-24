# `Particles<D>` store and field descriptors

Type: build
Status: open
Blocked by: 01

## Goal

The single struct-of-arrays Particle store every other module reads and writes.

Spec: [spec.md](../../sphiros-architecture/spec.md) §3.

## Scope

- `Particles<D>` with one named Kokkos View per field, default device memory space; vectors `View<Real*[D]>`, symmetric tensors `View<Real*[NSym(D)]>`, `using Real = double`.
- Slots: owned `[0, n_owned)`, then ghosts; `n_owned`, `n_ghost` accessors.
- `ensureCapacity(n)` growing every field together by a factor (1.25×).
- Field classes and the host-side field-descriptor list (name, View, class, halo point, output flag) from spec §3, including the leapfrog cross-step fields and the two optional groups (allocated only when requested).
- `int64` global id assignment (rank offset + local index).
- A permutation helper that reorders every field together.

## Acceptance criteria

- [ ] Unit tests for D = 1, 2, 3: capacity growth keeps data; a permutation keeps each Particle's fields together; optional groups are unallocated unless requested.
- [ ] `static_assert`s that the descriptor list covers every field.

## Out of scope

- Sorting policy (performance tuning).
