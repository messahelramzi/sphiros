# Restart check in 2D and 3D

Type: build
Status: done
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

- [x] In 2D and 3D, an interrupted and restarted run matches an uninterrupted one: bitwise on the same rank count, within the agreed tolerance on another (ctest `restart_end_to_end_{2d,3d}_*`).
- [x] The checkpoint round trip passes for D = 1, 2, 3 on 1 and 2 ranks.
- [x] OpenMP and CUDA.
- [x] Ticket 13's 2D/3D acceptance box is ticked, and spec §12 no longer lists the restart as unchecked.

## Decisions (user, 2026-12-25)

- Measured first, on planar Sod in 2D and 3D: a restart on the same rank count is bit for bit; on another it differs by at most 6e-16 (2D) and 4e-15 (3D) relative, as much as an uninterrupted run on another rank count.
- Same rank count: bit for bit, every output file and the series, in 2D and 3D as in 1D.
- Another rank count: each output array, and the series times, within a relative 1e-12 of its largest magnitude, against the uninterrupted run on the "before" rank count; the series names exactly. The runs are short (about 13 steps after the restart), so round-off cannot grow.
- Cases: planar Sod on [0, 1] × [0, 0.1] at spacing 0.02 (250 Particles, four mirror planes) and on [0, 1] × [0, 0.1]² at 0.025 (640 Particles, six mirror planes); the dt_min stops at step 0 and at step 9.

## Done

- `tests/io/end_to_end/check_restart.py` takes the case (`CASES`: its name, the two dt_min and the step of the mid-run stop, now asserted) and compares bit for bit, or within ROUND_OFF on another rank count in 2D and 3D. `restart_sod_2d.yaml`, `restart_sod_3d.yaml`. ctest `restart_end_to_end_{2d,3d}_{1_to_1,2_to_2,2_to_1,2_to_4}_ranks` (the 1D ones keep their names).
- `tests/driver/checkpoint.cpp`: the round trip, the read on another rank count and the dimension refusal typed over D = 1, 2, 3 (every other D refused).
- Mutations: in the reader, vector fields cut to one component, or all equal to the first; the 1D dimension check dropped; a 3D file marked 2D: all caught. End to end, v_half or u_half restored × (1 + 1e-9): caught in 2D (2 → 1) and 3D (2 → 4).
- Not covered: the stress fields, which a checkpoint refuses (`refuseEvolvedStress`, no evolved-stress material model yet).
- OpenMP: everything above. CUDA: the checkpoint tests on 1 and 2 ranks, and every end-to-end case on every rank pair (the CUDA check build, local and git-ignored, now builds the `sphiros` binary).

## Out of scope

- Changing the checkpoint format or the partition.
