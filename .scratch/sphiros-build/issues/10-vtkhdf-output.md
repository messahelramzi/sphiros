# VTKHDF output via PDI — 1D Sod runs end to end

Type: build
Status: open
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

- [ ] `sphiros examples/sod.yaml` runs to t_end on one rank and its output opens in ParaView as a time series.
- [ ] h5py reads ρ, p, u, v, x back with the right sizes and values for a small run.

## Out of scope

- Checkpoint (ticket 13).
