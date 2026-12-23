# PDI for I/O

Type: research
Status: resolved
Blocked by: 

## Question

How does PDI work for a Kokkos + MPI code? Cover: its data model (share/expose, the YAML spec tree), whether it accepts device Kokkos Views or needs host mirrors, the HDF5/MPI/pycall plugins and what each enables, and how the existing meshio wrapper (`src/io/pymeshio_wrapper.hpp`) could coexist with it or be replaced by pycall. Primary sources: PDI docs and plugin repos.

## Answer

Full note: `research/pdi-io.md` on local branch `research/pdi-io` (commit aa8467b). It is never merged.

- **Data model**: PDI is a declarative layer. The code lends named host buffers with `PDI_expose`, `PDI_share`/`PDI_reclaim` or `PDI_multi_expose`, and a YAML spec tree drives types, metadata (copied), data (referenced) and plugins. Events are synchronous, and PDI does no copying itself.
- **Kokkos**: there is no released Kokkos or GPU support. Device Views need a host mirror (`create_mirror_view` + `deep_copy`). Draft PR #1022 adds a `kokkos_view` type (LayoutRight only) but is not merged.
- **Parallel HDF5**: `decl_hdf5` with `communicator: $MPI_COMM_WORLD` (from the `mpi` plugin). Each rank's block is placed with `dataset_selection.start`. The app must compute per-rank offsets (`MPI_Exscan`) and the global count (`MPI_Allreduce`) and expose them as metadata.
- **pycall**: runs Python on events with zero-copy NumPy views, so meshio *output* works. *Input* is awkward because sizes must be known ahead. It conflicts with the `scoped_interpreter` in `pymeshio_wrapper.hpp`, since pybind11 can't run two interpreters.
- **ParaView**: PDI writes no XDMF or VTK. The app must write an `.xmf` sidecar or a VTKHDF layout.
- **Packaging**: Spack builtin has `pdi`, `pdiplugin-decl-hdf5` (+mpi), `pdiplugin-mpi` and `pdiplugin-pycall`. The latest release is 1.13.0. A no-op `mock_pdi` allows builds without PDI.
- **Caveat**: the particle YAML in the note is built from documented keys and has not been tested.

