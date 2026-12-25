# VTKHDF checkpoint and exact restart

Type: build
Status: done
Blocked by: 10, 12

## Goal

Stop and resume a run exactly.

Spec: [spec.md](../../sphiros-architecture/spec.md) §11, §6.1.

## Scope

- Checkpoint through PDI as a VTKHDF file (ADR 0010): point data of constant and evolved fields, half-step values, previous rates, plus time, step and dt_{n−1} as field data; `checkpoint: {prefix, every, keep}`.
- `--restart`: two-phase read (count, then data) with the VTKHDF reader from ticket 05, contiguous block per rank, then the one-time partition and the (Part, cell) sort; no extra rate evaluation.

## Acceptance criteria

- [x] In 1D: a run interrupted and restarted gives bit-identical output to an uninterrupted run, on the same rank count and on another one (`restart_end_to_end_{1_to_1,2_to_2,2_to_1,2_to_4}_ranks`).
- [x] In 2D and 3D (ticket 15): bit for bit on the same rank count, within a relative 1e-12 on another (the re-partition reorders the pair sums).

## Decisions (user, 2026-12-25)

- A restart always re-partitions and re-sorts by (Part, cell), so it may run on another rank count (1b).
- Every rank reads a contiguous block of the checkpoint; the partition takes Particles on every rank (2b). Rank 0 still gathers and sorts the Morton keys; the rows move rank to rank.
- Checkpoints never shorten dt; `every: {time: τ}` writes at the first observation at or after each kτ (3a).
- New: `time_integration.dt_min` (default 1e-30). A dt below it, or a NaN or infinite one, writes a checkpoint and stops, so the run can be restarted to debug.

## Done

- `src/driver/decomposition.hpp`: `partition` now takes Particles on any ranks. It works over the global bounding box; Morton keys are gathered to rank 0, which sorts them (ties by rank, then store order) and scatters each Particle's place back. Rows move by `MPI_Alltoallv`, one field at a time. From rank 0 alone it is the cold-start partition of ticket 12.
- `src/io`:
  - `StepInfo.field_data`: further FieldData scalars.
  - `writablePointData`: the PDI configuration also declares the half steps.
  - `VTKHDFStaging::writeFields`: writes non-selectable checkpoint fields.
  - `countVTKHDFPoints` and `readVTKHDF(path, RowRange)`: a hyperslab block, plus the FieldData into `PointCloud::field_data`.
- `src/driver/checkpoint.hpp`: `CheckpointWriter` (naming, timing, `keep`, the observer) and `readCheckpoint` (its block, the clock, refusals). `src/driver/prefix_directory.hpp` is shared with `OutputWriter`.
- `Clock.min_h_over_vsig`: the time loop stores the global bound after each evaluation. `runTimeLoop(..., resume)` resumes at a checkpoint's clock. `DtBelowMinimum` is the dt_min stop. `OutputWriter(..., resume)` goes on with the numbering and the series.
- `src/sphiros.cpp`: `--restart` (with a part_id check against the input), the checkpoint observer (last), and the dt_min stop (a checkpoint, then an error naming it; without a `checkpoint` section under `<simulation.name>_checkpoint`, pruning nothing).
- Review fixes: an infinite dt also stops the run; the debug-only writer no longer adopts or prunes files; named FieldData keys; one `equalBlock` for the partition and the read; the reader's include order; the Checkpoint, Restart and Clock glossary entries.
- Tests (OpenMP):
  - `decomposition` on 1–4 ranks: Particles spread over the ranks end in the blocks, and the order, of a rank-0 partition.
  - `checkpoint` on 1 and 2 ranks: the bit-for-bit round trip with uneven pieces, reading on another rank count, the refusals, and the observer (steps, time jumps over multiples, keep after a restart).
  - `time_loop`: a resumed run is the uninterrupted one bit for bit, with no extra evaluation or observation; the clock's CFL bound; the dt_min and NaN stops.
  - `output_observer`: numbering and series after a restart. Its temporary directories are now per rank count; a shared name made `output_observer_2_ranks` flaky under `ctest -j`.
  - `input_parse`: `dt_min`.
  - `restart_end_to_end_{1_to_1,2_to_2,2_to_1,2_to_4}_ranks` (`tests/io/end_to_end/check_restart.py`): the binary stopped by max_steps, and by dt_min (at step 0 and mid-run), then restarted, against an uninterrupted run. Every output file and the series agree bit for bit.
  - Mutations: partition 3/3, round trip 5/5 (after the refusal test checks its message), time loop 4/4, observer and output resume 6/6 (after two tests were tightened), end to end 1/1.
