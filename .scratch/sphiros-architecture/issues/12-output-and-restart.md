# Output and restart through PDI

Type: grilling
Status: open
Blocked by: 05, 07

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
