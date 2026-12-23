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
