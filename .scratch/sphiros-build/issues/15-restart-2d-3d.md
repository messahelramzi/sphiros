# Restart check in 2D and 3D

Type: build
Status: open
Blocked by: 13, 14

## Goal

Show that a checkpoint and restart in 2D and 3D gives the same results as an uninterrupted run, on the same and on other rank counts. Ticket 13 checked only 1D.

Spec: [spec.md](../../sphiros-architecture/spec.md) §6.1 (Restart), §11 (checkpoint), §12.

## Scope

- End-to-end restart tests for D = 2 and D = 3, in the manner of `tests/io/end_to_end/check_restart.py`:
  - an uninterrupted run;
  - a run stopped by `max_steps`, then restarted;
  - a run stopped by `dt_min`, then restarted.
- Cases. 2D: a small planar Sod or Sedov from `tests/validation/cases_2d.py`, with mirror planes so corner ghosts are exercised. 3D: a small 3D case, such as Sedov on an octant with three symmetry planes or a planar Sod in a box.
- Rank counts: 1→1, 2→2, 2→1 and 2→4 (as in ticket 13).
- The comparison criterion, per decision: bitwise on the same rank count; to round-off (a stated relative tolerance) on another, since a restart re-partitions and re-sorts by (Part, cell) and so changes the pair summation order.
- The checkpoint round trip (`tests/driver/checkpoint.cpp`) typed over D = 2 and 3 as well: vector fields (v, v_half, dvdt) with D components, Dimension refused across D.

## Acceptance criteria

- [ ] In 2D and 3D, an interrupted and restarted run matches an uninterrupted one: bitwise on the same rank count, within the agreed tolerance on another (ctest `restart_end_to_end_{2d,3d}_*`).
- [ ] The checkpoint round trip passes for D = 1, 2, 3 on 1 and 2 ranks.
- [ ] OpenMP and CUDA.
- [ ] Ticket 13's 2D/3D acceptance box is ticked, and spec §12 no longer lists the restart as unchecked.

## Decisions to agree before starting

- Is bitwise agreement expected on the same rank count in 2D/3D? It holds if the start-up and the restart sort give the same order on the same ranks. If not, the tolerance and its justification.
- The tolerance on another rank count, and over how many steps after the restart it is measured.
- The 3D case and its size: it must run in seconds.

## Out of scope

- Changing the checkpoint format or the partition.
