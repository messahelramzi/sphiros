SPHIROS
=======

.. image:: _static/sphiros-wordmark-paraview.*
   :alt: SPHIROS
   :width: 640px
   :align: center

**Smoothed Particle Hydrodynamics for InteRactions On KokkoS**

**SPHIROS** is a performance-portable SPH code for compressible multiphysics, from shocks and viscous
flows to solid mechanics. It runs on CPUs and GPUs using MPI and Kokkos. It is written in C++20
for distributed, heterogeneous machines: MPI between nodes, Kokkos on each node, so the same sources
run on CPUs (OpenMP) and GPUs (CUDA, HIP). It solves the Euler equations with a variable smoothing
length and the grad-h correction, in one, two or three dimensions, for several materials at once,
and is validated against exact solutions. Its formulation and validation cases follow the
:ref:`reference Fortran code <reference-fortran-code>` of Messahel and Zisis
[MZ2020-methodology]_ [MZ2020-validation]_.

.. figure:: validation/figures/sedov_2d_density.*
   :width: 45%
   :align: right

   A Sedov–Taylor blast in 2D (:doc:`validation/two_d`).

* :doc:`user/quickstart`: run the Sod shock tube in five minutes.
* :doc:`user/input`: every key of the input file.
* :doc:`theory/index`: the equations and their discretisation.
* :doc:`validation/index`: accuracy and convergence against exact solutions.
* :doc:`developer/index`: architecture, extending, testing.
* :doc:`api/index`: the public C++ interface; :doc:`developer/cpp_reference` for the complete Doxygen
  reference.

.. only:: html

   The `coverage report <coverage/index.html>`_ shows which lines of ``src/`` the tests run
   (:doc:`developer/testing`).

.. toctree::
   :maxdepth: 2
   :caption: User guide
   :hidden:

   user/index

.. toctree::
   :maxdepth: 2
   :caption: Theory
   :hidden:

   theory/index

.. toctree::
   :maxdepth: 2
   :caption: Validation
   :hidden:

   validation/index

.. toctree::
   :maxdepth: 2
   :caption: Developers
   :hidden:

   developer/index
   api/index
   references
