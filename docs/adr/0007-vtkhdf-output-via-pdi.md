# Output is VTKHDF written through PDI over an HDF5-written skeleton; checkpoints are a separate flat HDF5 file

Status: accepted (restart rule amended by ADR 0009; checkpoints and meshio input superseded by ADR 0010)

## Output

Output is one **VTKHDF** file per output step:
- an UnstructuredGrid with one `VTK_VERTEX` cell per Particle;
- one piece per MPI rank, where empty pieces are allowed;
- connectivity indices local to each piece.

Writing happens in two parts:
- **The skeleton.** `io` creates it with the HDF5 C API on rank 0: the `VTKHDF` root group and its `Type = "UnstructuredGrid"` (string) and `Version` attributes.
- **The data.** PDI's `decl_hdf5` plugin then writes every dataset into that file in parallel. `io` computes the piece sizes and offsets (`MPI_Exscan`, `MPI_Allreduce`) and passes them to PDI as metadata.

Two libraries write one file because **PDI 1.13.0 cannot write string attributes**. `decl_hdf5` maps only integer and float scalars to HDF5 types (`plugins/decl_hdf5/hdf5_wrapper.cxx:85-120`), and VTKHDF requires `Type` to be a string.

## PDI and staging

PDI is kept as the long-term I/O layer, because its Kokkos support will remove the host staging once it lands. Until then the staging is **temporary** and lives entirely in `io`:
- persistent host mirrors, one per output field;
- a synchronous `deep_copy`;
- a host reorder from the device's LayoutLeft (CUDA) to the row-major layout VTKHDF expects;
- vectors padded to 3 components and symmetric tensors to 6.

## Checkpoints

*Superseded by ADR 0010: checkpoints are VTKHDF files too, and meshio input is dropped.*

Checkpoints are **not** VTKHDF. Each is a separate HDF5 file written through PDI. It holds flat global arrays, ordered by rank, of every constant and evolved field, Leapfrog's half-step values and the previous step's rates (ADR 0003), plus time, step and dt_{n−1}. Restart restores them and continues exactly.

- **Reading** is two-phase: read the global count, allocate, then read the data.
- **Rank count.** Any rank count reads a contiguous block of the global range. The one-time spatial partition (ADR 0009) then assigns ownership; there is no migration.

## Considered options

- **Writing VTKHDF directly with parallel HDF5, without PDI.** Rejected: it would lose PDI's declarative I/O and its planned Kokkos support.
- **An XDMF sidecar.** Rejected in favour of a single self-describing format that ParaView and the validation tooling (h5py) both read.
- **One VTKHDF file holding every step (the VTKHDF 2.x `Steps` group).** Rejected: appending a different N per step in parallel is complex, and a crash would leave one large file at risk.
- **Using VTKHDF output as the checkpoint.** Rejected: output writes only selected fields, and per-rank pieces complicate restarting on a different rank count.
- **PDI `pycall` plus meshio for output.** Rejected: VTKHDF needs neither. The single pybind11 interpreter is used only for meshio input.

## Consequences

- **Two writers per output file.** The skeleton and the data are written by different libraries, and the HDF5 file must be closed between them. If PDI gains string-attribute support (an upstream contribution is offered), the skeleton can move into the YAML.
- **PDI is required** to build the application. `mock_pdi` is used only for unit-test builds.
- **Global ids** are assigned once when the initial Particles are created and written as point data. Every comparison between files uses the global id, never the array order.
