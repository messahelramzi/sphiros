# Output and restart through PDI

Type: grilling
Status: resolved
Blocked by: 05, 07
Assignee: Ramzi MESSAHEL

## Question

How does SPHiros do output and restart on top of PDI? Cover:

- **Staging**: device-to-host staging (persistent vs. temporary mirrors, sync vs. async), and whether to wait for PDI PR #1022.
- **Layout**: layout of multi-component fields (1-D per field, `[n][3]` LayoutRight, or a transposed PDI type) given LayoutLeft on CUDA.
- **Ownership of the wrapper**: who owns per-rank offset/count computation and global Particle IDs.
- **ParaView**: XDMF sidecar or VTKHDF, including edge cases such as ranks with zero Particles.
- **Python**: one process-wide Python interpreter shared by pycall and the meshio wrapper.
- **Restart**: restart and read with sizes unknown ahead, and repartitioning onto a different rank count.
- **Dependency**: whether PDI is mandatory or optional (`mock_pdi`).

See *PDI for I/O* for the facts.

Input from *Particle data model* (ADR 0003):
- there are no host mirrors in the core, so staging belongs to `io`;
- a host-side field-descriptor list (name, View, class, halo point, output flag) says what to write;
- an `int64` global id is each Particle's identity across reorders and restarts;
- rank-2 fields are LayoutLeft on CUDA.

Input from *Spatial dimension* (ADR 0005): fields have D components, with D in {1, 2, 3}, and symmetric tensors have NSym(D) = 1, 3 or 6. Decide how 1D and 2D data reach ParaView: pad to 3 components on output, or write D components and let the XDMF/VTKHDF sidecar describe them.

Input from *Reference parity and validation policy* (ADR 0006): the output format is **VTKHDF only**, written through PDI's HDF5 plugin. There is no XDMF, no d3plot and no converter. The validation tooling reads the VTKHDF with h5py. The "ParaView" item is therefore decided, apart from one fact to verify: can `decl_hdf5` write VTKHDF's required layout? That covers the `VTKHDF` group with its string attributes `Type` and `Version`, the per-rank `NumberOfPoints`/`Offsets` datasets, and the cell arrays for a point cloud. This also covers ranks with zero Particles.

## Answer

Resolved by grilling on 2026-12-24. The ADR is `docs/adr/0007-vtkhdf-output-via-pdi.md`.

**Fact checked this session.** PDI 1.13.0's `decl_hdf5` cannot write string attributes. `Attribute_op::do_write` takes its HDF5 type from `space(ref.type())`, which maps only signed, unsigned and float scalars to HDF5 integer and float types (`plugins/decl_hdf5/hdf5_wrapper.cxx:85-120`, read from a shallow clone of tag 1.13.0). VTKHDF's root `Type` attribute must be a string, so VTKHDF cannot be written from PDI YAML alone.

- **Format.** VTKHDF UnstructuredGrid with one `VTK_VERTEX` cell per Particle, one piece per rank (empty pieces allowed, connectivity local to each piece), and one file per output step (`<name>_NNNNNN.vtkhdf`, opened as a series by ParaView). There is no XDMF, no d3plot, and no single file holding every step.
- **Writers.**
  - `io` creates the skeleton on rank 0 through the HDF5 C API: the `VTKHDF` root group plus its `Type` (string) and `Version` attributes.
  - PDI `decl_hdf5` then writes all datasets in parallel into that file (`collision_policy` writes into the existing file).
  - Upstream string-attribute support for PDI is offered for later, not required.
- **Staging (temporary, until PDI supports Kokkos).** It lives entirely in `io`, so removing it later changes nothing outside `io`:
  - persistent host mirrors, one per output field, created on first use and regrown along with the `Particles` capacity;
  - a synchronous `deep_copy` at each output step, with no asynchronous staging;
  - a host-side reorder from LayoutLeft (CUDA) to a LayoutRight buffer;
  - vectors padded to 3 components and symmetric tensors to 6 (zeros where a component does not exist in lower D).
- **Offsets and identity.** `io` computes piece sizes and offsets (`MPI_Exscan`, `MPI_Allreduce`) for every write and passes them to PDI as metadata. Global ids are assigned once when the initial Particles are created (rank offset + local index), never change, and are written as point data.
- **Python.** No PDI `pycall` plugin. The single process-wide pybind11 interpreter is used only for meshio input. This removes the two-interpreter clash with `pymeshio_wrapper.hpp`.
- **Restart.** A separate HDF5 checkpoint written through PDI, not VTKHDF.
  - It holds flat global arrays, ordered by rank, of every constant and evolved field (Leapfrog half-step values included), plus time, step and dt.
  - Reading is two-phase: the global count, then allocate, then the data.
  - Any rank count reads a contiguous block of the global range, and the normal migration step then redistributes Particles spatially.
- **Dependency.** PDI is required for the application and stays the long-term I/O layer. `mock_pdi` is used only in unit-test builds.
