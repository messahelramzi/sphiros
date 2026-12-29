# VTKHDF is the one particle file format: initial Particles, output and checkpoints; meshio is dropped

Status: accepted (2026-12-24). Supersedes the *Checkpoints* section of ADR 0007 and its meshio input.

## Context

ADR 0007 chose VTKHDF for output, a separate flat HDF5 file for checkpoints, and meshio, through an
embedded pybind11 interpreter, for initial-Particle files. In the build, meshio failed: the version
Spack packages (5.0.1) calls `np.string_`, which numpy 2 removed, and every numpy built for current
Python is 2.x. The fixed meshio (5.3.x) is not in Spack. Keeping meshio would mean a Spack repo overlay
and an embedded Python interpreter only to read one kind of file.

## Decision

One format, a **VTKHDF UnstructuredGrid with one `VTK_VERTEX` cell per Particle**, read and written by
`io` through HDF5, serves three uses:

- **Initial Particles** (`particles.file`). The input names the file, the point-data array that holds
  each Particle's Part id, and a map from those ids to Parts, each with its constant mass:
  `file: {path: core.vtkhdf, part_field: partId, part_map: {1: {part: core, mass: 1.0e-3}}}`.
  The file holds `rho` and `u` per Particle (required) and `v` (optional, zero if absent). Pressure is
  not accepted anywhere in the input: lattice regions give `state: {rho, u, v}`, and the EOS computes p.
- **Output** (ADR 0007, unchanged): the selected fields plus x, global id and `part_id`.
- **Checkpoints.** The same layout with every checkpoint field as point data (constant, evolved,
  Leapfrog cross-step and previous rates; `inCheckpoint` in the field descriptors) in float64, and
  time, step and dt_{n−1} as field data. `--restart <file.vtkhdf>` reads it.

**Reading** is two-phase (the count, then the data). VTKHDF concatenates every piece in each dataset,
so any rank count can read a contiguous global block and ignore piece boundaries; vertex cells carry
no information the reader needs. The one-time partition (ADR 0009) then assigns ownership.

meshio, pybind11 and the embedded Python interpreter are removed from the build. Python stays only for
the validation tooling (h5py), outside the application.

## Considered options

- **Keep meshio, packaged at 5.3.x through a Spack repo overlay.** Rejected: an embedded interpreter
  and a repo overlay to read files the code can read with HDF5 directly.
- **Keep the flat-HDF5 checkpoint of ADR 0007.** Rejected: two readers for what is the same data. ADR
  0007's objections to a VTKHDF checkpoint do not hold: a checkpoint writes every checkpoint field, not
  the output selection, and concatenated pieces read back on any rank count.

## Consequences

- One HDF5 reader in `io` serves file input and restart; checkpoints open in ParaView.
- Initial-Particle files from other tools must be converted to VTKHDF first (VTK ≥ 9.2 and ParaView
  write it). `examples/sphere.pvtu` (VTK XML) is removed.
- Checkpoint files are larger than a flat file by the cell arrays (one int64 per Particle for
  connectivity and offsets, one byte for the type), a few percent of a checkpoint.
