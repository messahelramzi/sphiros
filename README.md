<p align="center">
  <img src="docs/_static/sphiros-wordmark-paraview.svg" alt="SPHIROS" width="640">
</p>

<p align="center"><b>Smoothed Particle Hydrodynamics for InteRactions On KokkoS</b></p>

[![CI](https://img.shields.io/github/actions/workflow/status/messahelramzi/sphiros/deploy.yml?branch=main&label=CI&logo=github)](https://github.com/messahelramzi/sphiros/actions/workflows/deploy.yml)
[![CUDA and HIP compile-only builds](https://img.shields.io/github/actions/workflow/status/messahelramzi/sphiros/ci-backends.yml?branch=main&label=CUDA%20%7C%20HIP%20compile-only&logo=github)](https://github.com/messahelramzi/sphiros/actions/workflows/ci-backends.yml)
[![Documentation](https://img.shields.io/github/deployments/messahelramzi/sphiros/github-pages?label=docs&logo=readthedocs&logoColor=white)](https://messahelramzi.github.io/sphiros/docs/)
[![Line coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fmessahelramzi.github.io%2Fsphiros%2Fcoverage%2Fbadge.json&logo=codecov&logoColor=white)](https://messahelramzi.github.io/sphiros/docs/coverage/)

- **Documentation:** [https://messahelramzi.github.io/sphiros/docs/](https://messahelramzi.github.io/sphiros/docs/) (HTML), [PDF manual](https://messahelramzi.github.io/sphiros/docs/sphiros.pdf)
- **Coverage report:** [https://messahelramzi.github.io/sphiros/docs/coverage/](https://messahelramzi.github.io/sphiros/docs/coverage/), the lines of `src/` the tests run (the badge above shows its line percentage)

Both are built and published by CI (`.github/workflows/deploy.yml`) at every push to `main`.

SPHIROS is a performance-portable SPH code for compressible multiphysics, from shocks and viscous flows to solid mechanics. It runs on CPUs and GPUs using MPI and Kokkos.

It is designed for high-performance computing (HPC): MPI for distributed memory and Kokkos for on-node parallelism, so the same sources run efficiently on CPUs, GPUs and APUs.

## Project Structure

```
sphiros
├── .github/workflows/            # CI: deploy.yml (build, tests, docs), ci-backends.yml, gpu.yml, sycl-nightly.yml
├── ci/                           # CI helper scripts (GPU tests, dependency installs)
├── cmake/                        # CMake modules (dependencies, Kokkos checks, coverage, forbidden includes)
├── config/                       # Spack environments (dev, CI, CUDA, HIP, Kokkos Tools) and the PDI recipe overlay
├── docs/                         # Sphinx + Doxygen documentation, coding standards
├── examples/                     # Input files
│   ├── sod.yaml                  # Sod shock tube (1D)
│   ├── sedov_2d.yaml             # Sedov–Taylor blast wave (2D, quarter domain)
│   ├── explosive_water.yaml      # An explosive against water (1D)
│   └── shock_bubble/             # Mach 1.22 shock on an R22 or helium cylinder (2D, half domain), with its Particle generator
├── src/                          # Source code
│   ├── common/                   # Real, small tensors, TypeList/TypeTable, parameter declarations
│   ├── driver/                   # Command line, start-up, time loop, output, checkpoints, decomposition
│   ├── eos/                      # Equations of state: ideal gas, stiffened gas, Tait, JWL,
│   │                             #   JWL isentrope, Mie–Grüneisen, water phase change; EOSType concept
│   ├── ghosts/                   # Ghost Particles: mirror planes (slip, stick, moving walls), periodic, MPI halo
│   ├── input/                    # Strict YAML input and the initial Particles
│   ├── io/                       # VTKHDF reading and writing (output and checkpoints)
│   ├── kernels/                  # SPH kernels: Gaussian (renormalised), cubic spline; KernelType concept
│   ├── material_models/          # Material models: Inviscid, Newtonian
│   ├── neighbour_search/         # Exact symmetric neighbours: ArborX BVH, brute force, distributed
│   ├── particles/                # The Particles<D> store and its field descriptors
│   ├── spatial_solvers/          # The SPH rates and the initial density summation
│   ├── time_integrators/         # Time integrators: leapfrog
│   ├── CMakeLists.txt
│   └── sphiros.cpp               # Main application entry point
├── tests/                        # Unit, end-to-end and validation tests (Google Test, pytest)
│   ├── docs/                     # The input reference documents every key
│   ├── driver/                   # Start-up, time loop, output, checkpoint and decomposition tests
│   ├── eos/                      # EOS per point, dispatch and concept tests
│   ├── ghosts/                   # Mirror, periodic and MPI ghost tests
│   ├── input/                    # Input parsing and initial-Particle tests
│   ├── io/                       # VTKHDF tests, and end-to-end runs read back with h5py
│   ├── kernels/                  # Kernel properties, reference values and concept tests
│   ├── material_models/          # Material-model tests
│   ├── neighbour_search/         # Neighbour sets against brute force, D = 1, 2, 3
│   ├── particles/                # Particle store tests
│   ├── spatial_solvers/          # SPH rate and density-initialiser tests
│   ├── standards/                # Build-rule tests (DEV-07 scan, toolchain checks)
│   ├── support/                  # The Google Test mains (Kokkos, MPI)
│   ├── time_integrators/         # Leapfrog tests
│   ├── validation/               # Validation against exact solutions: 1D Riemann problems (water
│   │                             #   cavitation included), 2D Sod and Sedov, viscous flows
│   └── CMakeLists.txt
├── .clang-format
├── .clang-tidy
├── .gitignore
├── CMakeLists.txt                # CMake build configuration
├── CONTRIBUTING.md
├── GLOSSARY.md                   # The project's vocabulary
├── README.md                     # Project documentation
└── LICENSE                       # License information
```

## Requirements

- C++20 compatible compiler (GCC & CLANG were tested so far)
- MPI library
- Kokkos with OpenMP support and accelerator support if necessary (Cuda, HIP, *etc*.)
- HDF5 (parallel)
- Yaml-CPP
- CLI11
- CMake
- ArborX
- PDI for IOs and relative plugins (decl_hdf5, MPI)
- Doxygen to build the documentation
- Lcov to generate coverage reports

## Building the Project

To build the project, follow these steps:

0. Pre-requirement: install the dependencies with Spack 1.2.3, from the environment files in
   `config/` (`spack-dev.yaml` for development, with the documentation tools and pytest;
   `spack-dev-cuda.yaml` for CUDA). Spack links everything with RPATHs: no `LD_LIBRARY_PATH`.
   ```bash
   git clone --depth=1 --branch v1.2.3 https://github.com/spack/spack.git
   . spack/share/spack/setup-env.sh
   spack env create sphiros-dev sphiros/config/spack-dev.yaml
   spack -e sphiros-dev install
   spack env activate sphiros-dev
   ```
   See `docs/user/install.rst` for the pinned versions and the GPU builds.

1. Navigate to the project directory:

   ```bash
   cd sphiros
   ```

2. Create a build directory:

   ```bash
   mkdir build
   cd build
   ```

3. Run CMake to configure the project:

   ```bash
   cmake -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=20 \
    -DCMAKE_CXX_COMPILER=mpicxx \
    -DCMAKE_CXX_EXTENSIONS=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \ -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
    -S ../
   ```

4. Build the project:

   ```bash
   make -j
   ```

## Running the Application

To run the application using MPI, use the following command:

```bash
mpirun -np <number_of_processes> build/src/sphiros path-to-input.yaml [--restart checkpoint.vtkhdf]
```

Replace `<number_of_processes>` with the desired number of MPI processes. The input file format is documented in the user guide (below).

Specify the number of OpenMP threads by defining the environment variable:
```bash
export OMP_NUM_THREADS=`<number_of_threads_per_process>`
```

For GPU applications, we consider one GPU per MPI rank and affinity should be automatically set by Kokkos and hwloc.

To print the configuration, add the option *--kokkos-print-configuration* to the execution command-line. For more details, please visit [Kokkos documentation](https://kokkos.org/kokkos-core-wiki/ProgrammingGuide/Initialization.html).

## Documentation

The user guide (installation, input reference, output, restart), the theory manual, the validation
results and the developer guide with the C++ API reference are built with Sphinx, Breathe and Doxygen.
They need Doxygen, Sphinx with `sphinx_rtd_theme`, `breathe` and `myst_parser`, matplotlib, numpy,
h5py, and a LaTeX with `dvisvgm` (and `latexmk` for the PDF). From the sphiros root after CMake
configuration:
```bash
cmake --build build --target doc       # HTML: build/docs/html/index.html
cmake --build build --target doc_pdf   # PDF:  build/docs/latex/sphiros.pdf
```
Warnings are errors. See `docs/developer/documentation.rst` for how the documentation is organised.
The published documentation is at [https://messahelramzi.github.io/sphiros/docs/](https://messahelramzi.github.io/sphiros/docs/).

## Profiling

Every kernel is labelled and every phase opens a Kokkos Tools region (`src/common/profiling.hpp`), so
the [Kokkos Tools](https://github.com/kokkos/kokkos-tools) show where the time goes, phase by phase.
Install them in their own Spack environment and load one at run time:
```bash
spack env create sphiros-tools config/spack-tools.yaml && spack -e sphiros-tools install
T=$(spack -e sphiros-tools location --env)/.spack-env/view/lib
mpiexec -n 4 sphiros examples/sedov_2d.yaml --kokkos-tools-libs=$T/libkp_space_time_stack.so
```
See `docs/developer/profiling.rst` for the region tree and the naming rules.

## Building coverage report

Configure a `Debug` build with `-DSPHIROS_COVERAGE=ON` (GCC, with lcov 2 and genhtml on the `PATH`:
both are in `config/spack-ghci.yaml`) and build the target `coverage`. It runs the tests, without the
validation gates and the long simulation runs labelled `slow`, and writes the coverage of `src/` to
`build-coverage/coverage/html/index.html`:
```bash
cmake -B build-coverage -S . -DCMAKE_BUILD_TYPE=Debug -DSPHIROS_COVERAGE=ON
cmake --build build-coverage -j 4
cmake --build build-coverage --target coverage
```
The target `doc` of the same build then publishes the report in the documentation, under `coverage/`
(or another build's, with `-DSPHIROS_COVERAGE_REPORT=<path>/coverage/html`, as CI does). See
`docs/developer/testing.rst`. CI's report: [https://messahelramzi.github.io/sphiros/docs/coverage/](https://messahelramzi.github.io/sphiros/docs/coverage/).

## References

SPHIROS's formulation, equations of state and 1D validation cases come from the reference Fortran
code of Messahel and Zisis, which is not distributed with SPHIROS. It is published in four chapters
of H. Khawaja, M. Moatamedi (eds.), *Multiphysics Modelling of Fluid-Particulate Systems*,
Multiphysics: Advances and Applications, Academic Press, 2020, ISBN 9780128183458:

- R. Messahel, I. Zisis, "10 - Introduction: smoothed particle hydrodynamics modeling of shocks",
  pp. 285–292, [doi:10.1016/B978-0-12-818345-8.00010-X](https://doi.org/10.1016/B978-0-12-818345-8.00010-X)
- R. Messahel, I. Zisis, "11 - Methodology: smoothed particle hydrodynamics modeling of shocks",
  pp. 293–315, [doi:10.1016/B978-0-12-818345-8.00011-1](https://doi.org/10.1016/B978-0-12-818345-8.00011-1)
- R. Messahel, I. Zisis, "12 - Validation: smoothed particle hydrodynamics modeling of shocks",
  pp. 317–353, [doi:10.1016/B978-0-12-818345-8.00012-3](https://doi.org/10.1016/B978-0-12-818345-8.00012-3)
- R. Messahel, I. Zisis, "13 - Conclusion: smoothed particle hydrodynamics modeling of shocks",
  pp. 355–356, [doi:10.1016/B978-0-12-818345-8.00013-5](https://doi.org/10.1016/B978-0-12-818345-8.00013-5)

SPHIROS does not aim to reproduce its results: it is validated against exact solutions.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.
