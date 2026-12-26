# SPHiros Project

This project implements a Smoothed Particle Hydrodynamics (SPH) hydrocode designed for high-performance computing (HPC) environments. It leverages Kokkos to achieve portability and efficient execution on diverse hardware architectures (CPUs, GPUs, APUs, *etc*.). The code supports hybrid parallelism using MPI for distributed memory and Kokkos for on-node parallelism, enabling scalable simulations across diverse hardware architectures.

## Project Structure

```
sphiros
├── .github/           
│   ├── workflows      
│   │   ├── deploy.yml      
├── config/                       # Spack recipies and other config files
├── docs/                         # Sphinx + Doxygen documentation, ADRs, coding standards
├── examples/                     # An example folder: Mesh and input files
│   ├── sod.yaml                  # Sod shock tube example
├── src/                          # Source code directory
│   ├── common/                   # Real, small tensors, TypeList/TypeTable, parameter declarations
│   ├── driver/                   # Command line and the start-up dispatch
│   ├── eos/                      # Equations of state
│   │   ├── eos_base.hpp          # CRTP base and the EOSType concept
│   │   ├── ideal_gas.hpp         # Ideal gas EOS
│   │   ├── stiffened_gas.hpp     # Stiffened gas EOS
│   │   ├── eos_types.hpp         # The EOS type list and table
│   ├── input/                    # Strict YAML input and the initial Particles
│   ├── io/                       # VTKHDF reading (output and checkpoints later)
│   ├── kernels/                  # SPH kernels: Gaussian (renormalised), cubic spline; KernelType concept
│   ├── neighbour_search/         # Exact symmetric neighbours: ArborX BVH and brute force
│   ├── material_models/          # Material models (Inviscid now; Newtonian, elastic, elasto-plastic later)
│   ├── particles/                # The Particles<D> store and field descriptors
│   ├── spatial_solvers/          # SPH spatial approximations
│   ├── time_integrators/         # Time integrators: Leap-Frog
│   ├── CMakeLists.txt    
│   └── sphiros.cpp               # Main application entry point
├── tests/                        # Unitary and regressions tests using Google Test framework
│   ├── driver/                   # Start-up dispatch and command-line tests
│   ├── eos/                      # EOS per point, dispatch and concept tests
│   ├── input/                    # Input parsing and initial-Particle tests
│   ├── io/                       # VTKHDF reader tests
│   ├── kernels/                  # Kernel properties, reference values and concept tests
│   ├── material_models/          # Material-model tests
│   ├── neighbour_search/         # Neighbour sets against brute force, D = 1, 2, 3
│   ├── particles/                # Particle store tests
│   ├── standards/                # Build-rule tests (DEV-07 scan, toolchain checks)
│   └── CMakeLists.txt    
├── .clang-format
├── .clang-tidy 
├── .gitignore
├── CMakeLists.txt        # CMake build configuration
├── CMakePresets.json
├── CONTRIBUTING.md
├── README.md             # Project documentation
└── LICENSE               # License information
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

0. Pre-requirement: Install dev environment using Spack
   ```bash
   git clone --depth=2 https://github.com/spack/spack.git
   . spack/share/spack/setup-env.sh
   spack env create sphiros sphiros/spack-[openmp_or_cuda].yam
   spack install
   ```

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

## Building coverage report

From sphiros root after CMake configuration:
```bash
bash ./scripts/generate_coverage.sh
```

## License

This project is licensed under the MIT License. See the LICENSE file for more details.
