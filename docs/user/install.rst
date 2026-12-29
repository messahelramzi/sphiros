Installation
============

Requirements
------------

SPHIROS is a C++20 code built with CMake. It needs:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - dependency
     - minimum
     - used for
   * - CMake
     - 3.25.2
     - the build
   * - a C++20 compiler
     - GCC 11.1, Clang 15
     - GCC 13 and CUDA 13 are tested; NVCC 12.2, ROCm 6.2 and oneAPI 2024.2.1 are the documented floors
   * - MPI
     - (Open MPI 5.0 in CI)
     - distributed memory
   * - Kokkos
     - 5.2 (C++20)
     - on-node parallelism: OpenMP, CUDA, HIP
   * - ArborX
     - 2.1
     - neighbour search
   * - HDF5, parallel
     - 1.10.7
     - files
   * - PDI
     - 1.13
     - output and checkpoints, with the ``decl_hdf5`` (``+mpi``) and ``mpi`` plugins, ``~python``
   * - yaml-cpp
     - 0.8
     - the input file
   * - CLI11
     - 2.7
     - the command line
   * - GoogleTest
     - any recent
     - the C++ tests (optional)
   * - Python 3 with numpy, h5py and pytest
     - any recent
     - the validation suite and the end-to-end tests (optional)

Kokkos must be built **without** relaxed constexpr (``Kokkos_ENABLE_CUDA_CONSTEXPR=OFF``, the
default): configuration stops if it is on.

The pinned set CI uses is the Spack environment ``config/spack-ghci.yaml``, built with Spack 1.2.3
and GCC 13: Kokkos 5.3.1 ``cxxstd=20``, ArborX 2.1, PDI 1.13.0, HDF5 1.14.6 ``+mpi +shared``,
Open MPI 5.0.10, yaml-cpp 0.8.0 and CLI11 2.7.2. Spack 1.2.3's recipes stop short of Kokkos 5.3.1
and CLI11 2.7.2: the environment builds those from their release tags (git versions,
``kokkos@git.5.3.1=5.3.1``). PDI 1.13.0 and its plugins come from SPHIROS's overlay of three recipes,
``config/spack-repo``, which the environment lists ahead of Spack's. The CUDA and HIP compile-only jobs use
``config/spack-ci-cuda.yaml`` (CUDA 13.3.0) and ``config/spack-ci-hip.yaml`` (ROCm 7.2.3). To
reproduce the OpenMP set::

   git clone --depth=1 --branch v1.2.3 https://github.com/spack/spack.git
   . spack/share/spack/setup-env.sh
   spack env create sphiros config/spack-ghci.yaml
   spack -e sphiros install

For local development, ``config/spack-dev.yaml`` adds to it the docs tools and pytest (the
``sphiros-dev`` environment) and ``config/spack-dev-cuda.yaml`` is its CUDA counterpart
(``cuda_arch=86``: set your GPU's)::

   spack env create sphiros-dev config/spack-dev.yaml
   spack -e sphiros-dev install
   spack env activate sphiros-dev

For a GPU build, ask Spack for a Kokkos and an ArborX with the backend, for example
``kokkos@5.2.2 +cuda cuda_arch=89 +wrapper cxxstd=20`` and ``arborx@2.1 +cuda +mpi``.

Spack links every library it installs with an RPATH to its own dependencies, and SPHIROS' CMake
records where the PDI plugins are (``SPHIROS_PDI_PLUGIN_PATH``, below): ``sphiros`` then runs without
``LD_LIBRARY_PATH`` or ``PDI_PLUGIN_PATH``, and without activating the environment (with CUDA,
CMake also adds the CUDA runtime's directory, which nvcc keeps out of RPATHs). Dependencies
installed by hand need the same RPATHs: ``ci/install-deps.sh`` builds PDI with
``CMAKE_INSTALL_RPATH='$ORIGIN;$ORIGIN/../..'`` for its embedded paraconf, libyaml and spdlog.

Building
--------

.. code-block:: bash

   cmake -S . -B build -G Ninja \
         -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_CXX_COMPILER=mpicxx \
         -DCMAKE_PREFIX_PATH=<spack view or install prefixes>
   cmake --build build -j
   cmake --install build --prefix <prefix>   # optional: <prefix>/bin/sphiros, with its RPATH

The executable is ``build/src/sphiros``. The backend is whatever Kokkos was built with: the same
sources build for OpenMP, CUDA and HIP. With CUDA, the compiler is Kokkos' ``nvcc_wrapper`` (set
``OMPI_CXX`` to it when compiling through ``mpicxx``).

A ``CMakePresets.json`` of your own, with your machine's prefix paths, stays local: the repository
ignores it.

Build options
-------------

``SPHIROS_DIMENSIONS`` (default ``1;2;3``)
   The spatial dimensions compiled in. Each dimension instantiates the whole solver, so trimming the
   list shortens the build; an input with another dimension is refused at start-up.

``SPHIROS_KERNELS`` (default: all eight, ``SPHIROS_ALL_KERNELS``)
   The kernels compiled in, likewise: each one instantiates the solver for every dimension and
   scheme, so a build for one kernel, such as ``-DSPHIROS_KERNELS=WendlandC2``, is much shorter. A
   build directory configured before a kernel was added keeps its cached list; reconfigure with the
   option to add it.

``SPHIROS_PDI_PLUGIN_PATH`` (found when empty)
   The directories of the PDI ``decl_hdf5`` and ``mpi`` plugins, written into the PDI configuration
   of the output, so that ``sphiros`` finds them without ``PDI_PLUGIN_PATH``. Configuration stops
   if a plugin is not found next to ``libpdi``, in ``PDI_PLUGIN_PATH`` or under
   ``CMAKE_PREFIX_PATH``. ``PDI_PLUGIN_PATH``, when set at run time, is searched first.

``SPHIROS_ENABLE_GPU_AWARE_MPI`` (default ``OFF``)
   Hand device buffers to MPI in the halo exchange. Needs a CUDA- or ROCm-aware MPI. Off, the halo
   is staged through host memory.

``SPHIROS_ENABLE_TESTS`` (default ``ON``)
   Build the tests (:doc:`../developer/testing`).

``SPHIROS_TEST_PYTHON``, ``SPHIROS_TEST_PYTHONPATH``
   A Python with numpy, h5py and pytest, for the validation suite and the file end-to-end tests;
   without it those tests are skipped.

``SPHIROS_ENABLE_DOCS`` (default ``ON``)
   The documentation targets, when Doxygen and Sphinx are found (below).

``SPHIROS_COVERAGE`` (default ``OFF``)
   Compile with ``--coverage -O1`` (GCC; use with ``CMAKE_BUILD_TYPE=Debug``) and add the target
   ``coverage``, which runs the tests and writes an lcov HTML report (:doc:`../developer/testing`).

``SPHIROS_TEST_THREADS`` (default ``1``; a quarter of the cores with ``SPHIROS_COVERAGE``)
   OpenMP threads per process of the tests that run simulations; each reserves its ranks × threads
   cores from ``ctest -j``.

``SPHIROS_COVERAGE_REPORT`` (default ``<build>/coverage/html``)
   The coverage report the target ``doc`` publishes under ``coverage/``, when it exists.

Checking the build
------------------

.. code-block:: bash

   ctest --test-dir build -LE validation -j 8     # unit and end-to-end tests, a few minutes
   ctest --test-dir build -L validation           # the validation gates, longer (Validation chapter)

Building this documentation
---------------------------

The documentation needs Doxygen, Sphinx with ``sphinx_rtd_theme``, Breathe and ``myst_parser``,
matplotlib, numpy and h5py, and a LaTeX with ``dvisvgm`` for the maths (TeX Live or TinyTeX;
``latexmk`` for the PDF):

.. code-block:: bash

   cmake --build build --target doc       # HTML: build/docs/html/index.html
   cmake --build build --target doc_pdf   # PDF:  build/docs/latex/sphiros.pdf

Warnings are errors, in Doxygen and in Sphinx.
