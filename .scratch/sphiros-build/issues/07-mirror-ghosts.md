# Mirror-plane ghosts on one rank

Type: build
Status: done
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

- [x] Tests: for planes in D = 1, 2, 3, ghost positions/velocities match the reflection rules; corner images exist; Ω copy follows the source.

## Out of scope

- MPI halo (ticket 12).

## Done

- `src/ghosts/ghost_refresh.hpp`: `GhostRefresh<D>` with `haloPointOne(particles, κ)` (resets ghosts, MPI slot for ticket 12, then mirror) and `haloPointTwo(particles)`.
- `src/ghosts/mirror_ghosts.hpp`: `MirrorGhosts<D>`. Sources are all Particles already in the store (Owned, later + MPI ghosts) within κh_max of a plane (|d| < κh_max, as in the reference Fortran code). One image per non-empty set of mutually orthogonal planes in reach: faces, 2D corners, 3D edges and vertices, as successive reflections; for orthogonal planes this is the reference Fortran code's corner rule (stick∘stick = +v, slip∘slip = −v), and mixed slip/stick corners are well defined. Fields with `HaloPoint::One` are copied by descriptor; x, v reflected; s' = RsR; history copied. Halo point 2 copies `HaloPoint::Two` fields from the source index and reflects ∇v (R∇vR slip, −∇vR stick). Count by scan, then fill; plane loops use 0/1 factors (G-02).
- Decisions (user, 2026-12-24): planes must be pairwise orthogonal or parallel, rejected at start-up by `input` (`planePair` in `common/plane_pair.hpp`, tolerance 1e-9 on |cos|, shared with `ghosts`); parallel planes never combine. s and ∇v implemented now.
- At most 16 planes; image sets hold at most D planes. Halo point 2 throws if the store changed since halo point 1. `grad_v(i, a, b) = ∂v_a/∂x_b` documented (the stick rule −∇vR depends on it).
- `MirrorType` moved to `common/choices.hpp` so `ghosts` does not depend on `input`.
- Tests: `tests/ghosts/mirror_ghosts.cpp`, 18 tests, hand-worked literals, OpenMP and CUDA; `InputParse.MirrorPlanesMustBeOrthogonalOrParallel`. Ten mutations caught; `|d| < reach` → `d > −reach` survives, equivalent for Particles inside the domain.
- The driver builds `GhostRefresh` from `SimulationInput::mirror_planes` with the time loop (ticket 08+).
