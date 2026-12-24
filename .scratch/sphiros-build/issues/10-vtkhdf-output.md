# VTKHDF output via PDI — 1D Sod runs end to end

Type: build
Status: done
Blocked by: 02, 09

## Goal

Write results ParaView and the validation tooling can read; first full 1D Sod run on one rank.

Spec: [spec.md](../../sphiros-architecture/spec.md) §11.

## Scope

- `io` writes one VTKHDF UnstructuredGrid file per output step: rank-0 skeleton through the HDF5 C API (`Type`, `Version` strings), datasets through PDI `decl_hdf5` in parallel; one vertex cell per Particle, one piece per rank.
- Offsets via `MPI_Exscan`/`MPI_Allreduce`; x, global id and `part_id` always written; `units` label in metadata.
- Host staging private to `io`: persistent mirrors, synchronous `deep_copy`, LayoutLeft → LayoutRight, vectors padded to 3 and tensors to 6.
- `output: {prefix, every, fields}` observer; `mock_pdi` only in unit tests.

## Acceptance criteria

- [x] `sphiros examples/sod.yaml` runs to t_end on one rank and its output opens in ParaView as a time series.
- [x] h5py reads ρ, p, u, v, x back with the right sizes and values for a small run.

## Out of scope

- Checkpoint (ticket 13).

## Done

- `src/io/vtkhdf_writer.{hpp,cpp}`: `PdiSession` (PDI for the process, one configuration generated from the field descriptor table: datasets grouped by padded component count, so one configuration serves every D and field selection) and `writeVTKHDF(path, Piece, StepInfo, comm)`: the HDF5 skeleton on rank 0, then the per-point datasets through decl_hdf5 on the ranks with Particles.
- `src/io/vtkhdf_staging.hpp`: `VTKHDFStaging<D>`: persistent host mirrors per field (recreated when the store's allocation changes), synchronous deep_copy, Owned rows to row-major, vectors padded to 3, symmetric tensors to 6 in VTK order (xx, yy, zz, xy, yz, xz), grad_v to 9.
- `src/driver/output_observer.hpp`: `OutputWriter<D>`: `every.steps` or `every.time`, `<prefix>_NNNNNN.vtkhdf` and `<prefix>.vtkhdf.series`, the prefix's directory created; a selected field of an unallocated group is a start-up error. `Observer<D>` gained `next_time`, and the time loop lands dt on it (and sets t to it exactly).
- `sphiros examples/sod.yaml` writes 21 files at t = 0, 0.01, …, 0.2 (1123 steps with the landings, 2.5 s).
- Decisions (user, 2026-12-24, spec §11): dt clamped onto output times; a `.series` index; tests through the real PDI, read back (no `mock_pdi` until a PDI-less build is needed).
- Checked with VTK 9.5.1's vtkHDFReader: points, vertex cells, padded components, values, multi-piece files as a PartitionedDataSet, empty pieces as empty partitions. ParaView 6.1.1 (pvpython) opens `out/sod.vtkhdf.series` as 21 time steps, t = 0 … 0.2, 450 points; the system ParaView 5.11 has no reader for `.vtkhdf`.
- Tests: `vtkhdf_writer` (8, on 1 and 2 ranks: skeleton, counts, per-piece offsets and connectivity, global id, part_id, padded fields in 1D/2D/3D, an empty piece, no Particles anywhere, the reader round trip, a non-selectable field refused); `output_observer` (3, on 1 and 2 ranks); a new `time_loop` test for landing on observer times; `output_end_to_end_run` + `output_end_to_end_h5py` (sphiros on tests/io/end_to_end/small_tube.yaml, then h5py checks sizes and the t = 0 values against the lattice), enabled when `SPHIROS_TEST_PYTHON` names a Python with h5py. OpenMP 195/195; the output tests also on CUDA, 1 and 2 ranks. Mutations caught: 7 of 8 (the survivor, dropping the rank-0 reset after MPI_Exscan, is equivalent under Open MPI).
- Review follow-ups (2026-12-24): HDF5 and paraconf returns checked; PDI's configuration freed when init fails; the output set-up joins the MPI_Abort path (it has a broadcast); .series names JSON-escaped; the landing rule became "remaining ≤ dt (1 + 1e-6)", so no sliver step is left; `Observer` has no default constructor and `OutputWriter` cannot be copied; one `paddedComponents` table; the staging's row-major buffers are persistent too. The h5py check now covers every file (cells, offsets, connectivity, ids, p from the EOS and h from ρ at the same tⁿ), and `sod_example_run` + `sod_example_h5py` run examples/sod.yaml. OpenMP 197/197.
