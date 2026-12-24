# Mirror-plane ghosts on one rank

Type: build
Status: open
Blocked by: 02

## Goal

The mirror provider behind the ghost-refresh seam.

Spec: [spec.md](../../sphiros-architecture/spec.md) §8.

## Scope

- Ghost-refresh seam with providers run in order (MPI halo slot left empty for now, then mirror).
- Mirror ghosts from owned (later + MPI ghosts) Particles within κh_max of each plane, appended after owned; corners through plane intersections in 2D/3D.
- `slip` (reflect normal velocity) and `stick` (v_g = −v), per plane; each mirror ghost stores its source index.
- Halo-point-2 copy of Ω (later ∇v) from the source index.

## Acceptance criteria

- [ ] Tests: for planes in D = 1, 2, 3, ghost positions/velocities match the reflection rules; corner images exist; Ω copy follows the source.

## Out of scope

- MPI halo (ticket 12).
