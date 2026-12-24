# Toolchain and dependency compatibility

Type: research
Status: open
Blocked by: 20

## Question

Which versions of Kokkos, ArborX, PDI (plus decl_hdf5 and mpi plugins), HDF5, yaml-cpp, CLI11, pybind11/meshio and MPI are mutually compatible for C++20 on the OpenMP, CUDA and HIP backends plus SYCL **compile support only** (*SYCL commitment*: the minimum oneAPI version for the chosen Kokkos, and whether that Kokkos and ArborX compile for `spir64`; no SYCL runtime questions)? Gather:
- ArborX v2.1's tested Kokkos range (CI tests 4.5/4.6) versus Kokkos 5.x, which pacman uses and this machine has (5.1.1, 5.2.2);
- the minimum NVCC and ROCm for each Kokkos;
- `Kokkos_ENABLE_CUDA_CONSTEXPR` behaviour;
- whether Spack can concretise the set (`config/spack-ghci.yaml`);
- the status of PDI's Kokkos support (PR #1022);
- what a self-hosted GPU GitHub runner needs.
